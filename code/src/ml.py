# -*- coding: utf-8 -*-
"""统计分析三：可解释机器学习（XGBoost + SHAP + 决策曲线 + 时间外部验证）。"""
import os, json
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.metrics import (roc_auc_score, roc_curve, brier_score_loss,
                             accuracy_score, confusion_matrix)
from sklearn.calibration import calibration_curve
from .config import CACHE, TAB, SEED, TRAIN_YEARS, TEST_YEAR, SCL_ANX10, SCL_SLEEP3, SCL_FEATURES
from .analysis import boot_auc_ci, fmt_p, delong_test

SLEEP_COLS = [f'Q{i}' for i in SCL_SLEEP3]
ANX_COLS = [f'Q{i}' for i in SCL_ANX10]
ALL_COLS = [f'Q{i}' for i in SCL_FEATURES]
# 行为化清单条目池：辅导员 30 秒内可直接询问、无需量表施测的行为/躯体表现
BEHAV_COLS = [f'Q{i}' for i in (44, 64, 66, 19, 60, 14)]

MODELS = {
    'M0 仅性别': ['sex'],
    'M1 睡眠三题+性别': SLEEP_COLS + ['sex'],
    'M2 焦虑十题+性别': ANX_COLS + ['sex'],
    'M3 焦虑+睡眠+性别': ANX_COLS + SLEEP_COLS + ['sex'],
    'M5 行为清单（睡眠3+食欲2+精力1+性别）': BEHAV_COLS + ['sex'],
    'M4 全条目（77题+性别，参照）': ALL_COLS + ['sex'],
}

LABELS = {
    'Q44': '入睡困难', 'Q64': '醒得太早', 'Q66': '睡得不稳不深',
    'Q19': '食欲减退', 'Q60': '进食过多', 'Q14': '精力下降',
    'sex': '性别',
}


def fit_xgb(Xtr, ytr, Xva, yva):
    clf = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=2.0, reg_alpha=0.0, objective='binary:logistic',
        eval_metric='auc', early_stopping_rounds=80, random_state=SEED,
        n_jobs=4, tree_method='hist')
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return clf


def dca(y, p, thresholds=np.arange(0.01, 0.61, 0.01)):
    n = len(y)
    out = []
    prev = y.mean()
    for t in thresholds:
        tp = ((p >= t) & (y == 1)).sum()
        fp = ((p >= t) & (y == 0)).sum()
        nb = tp / n - fp / n * (t / (1 - t))
        out.append({'阈概率': round(t, 3), '净收益': nb})
    return pd.DataFrame(out), prev


def main():
    d = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    d = d.dropna(subset=['dep_pos'] + ALL_COLS)
    tr = d[d['year'].isin(TRAIN_YEARS)].copy()
    te = d[d['year'] == TEST_YEAR].copy()
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(tr))
    nva = int(0.15 * len(tr))
    va, trn = tr.iloc[idx[:nva]], tr.iloc[idx[nva:]]
    print(f'train={len(trn)}  valid={len(va)}  test={len(te)}  阳性率 train={trn.dep_pos.mean():.3f} test={te.dep_pos.mean():.3f}')

    perf, preds, models = [], {}, {}
    for i, (name, cols) in enumerate(MODELS.items()):
        clf = fit_xgb(trn[cols], trn['dep_pos'], va[cols], va['dep_pos'])
        p_va = clf.predict_proba(va[cols])[:, 1]
        p_te = clf.predict_proba(te[cols])[:, 1]
        models[name] = clf
        preds[name] = (p_te, p_va)
        y = te['dep_pos'].values
        auc = roc_auc_score(y, p_te)
        lo, hi = boot_auc_ci(y, p_te, B=500, seed=SEED + i)
        # 阈值在验证集按约登指数确定，再原样用于测试集（避免测试集泄漏）
        fpr_v, tpr_v, thr_v = roc_curve(va['dep_pos'], p_va)
        j = np.argmax(tpr_v - fpr_v)
        cut = float(np.clip(thr_v[j], 0.001, 0.999))
        yhat = (p_te >= cut).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
        perf.append({'模型': name, '特征数': len(cols),
                     'AUC(测试)': round(auc, 3), '95%CI': f'[{lo:.3f}, {hi:.3f}]',
                     'AUC(验证)': round(roc_auc_score(va['dep_pos'], p_va), 3),
                     '约登阈值': round(cut, 3),
                     '准确率': round(accuracy_score(y, yhat), 3),
                     '敏感度': round(tp / (tp + fn), 3),
                     '特异度': round(tn / (tn + fp), 3),
                     'Brier': round(brier_score_loss(y, p_te), 4),
                     '最佳迭代': int(clf.best_iteration)})
    perf = pd.DataFrame(perf)

    y = te['dep_pos'].values
    cmp_rows = []
    pairs = [('M5', 'M1'), ('M2', 'M1'), ('M4', 'M5'), ('M4', 'M2'), ('M3', 'M2')]
    keys = list(MODELS)
    for a, b in pairs:
        ka = [k for k in keys if k.startswith(a)][0]
        kb = [k for k in keys if k.startswith(b)][0]
        diff, z, p = delong_test(y, preds[ka][0], preds[kb][0])
        cmp_rows.append({'比较': f'{a} vs {b}', 'ΔAUC': round(diff, 4), 'z': round(z, 2), 'p': fmt_p(p)})
    cmp = pd.DataFrame(cmp_rows)

    # ---- SHAP：主图用行为清单模型；敏感性用全条目模型 ----
    def shap_table(key, fname):
        clf = models[key]
        cols = MODELS[key]
        X = te[cols]
        expl = shap.TreeExplainer(clf)
        sv = expl.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.shape[1] != X.shape[1]:
            sv = sv.reshape(len(X), -1)
        mabs = np.abs(sv).mean(axis=0)
        t = pd.DataFrame({'特征': cols, 'mean|SHAP|': mabs})
        t['排名'] = t['mean|SHAP|'].rank(ascending=False).astype(int)
        t['条目释义'] = [LABELS.get(f, f) for f in t['特征']]
        t['是否睡眠条目'] = ['是' if f in SLEEP_COLS else '否' for f in t['特征']]
        t = t.sort_values('排名')
        t.to_excel(os.path.join(TAB, fname), index=False)
        return t, sv, X

    imp5, sv5, X5 = shap_table('M5 行为清单（睡眠3+食欲2+精力1+性别）', '表7a_SHAP_行为清单模型.xlsx')
    np.save(os.path.join(CACHE, 'shap_values.npy'), sv5.astype(np.float32))
    X5.to_parquet(os.path.join(CACHE, 'shap_X.parquet'))
    imp4, _, _ = shap_table('M4 全条目（77题+性别，参照）', '表7b_SHAP_全条目模型.xlsx')
    imp1, _, _ = shap_table('M1 睡眠三题+性别', '表7c_SHAP_睡眠三题模型.xlsx')

    # ---- 校准 ----
    p_te_best = preds['M5 行为清单（睡眠3+食欲2+精力1+性别）'][0]
    frac, mean_pred = calibration_curve(y, p_te_best, n_bins=10, strategy='quantile')
    calib = pd.DataFrame({'预测概率': mean_pred, '实际阳性率': frac})
    calib.to_excel(os.path.join(TAB, '表8_校准曲线数据.xlsx'), index=False)

    # ---- DCA ----
    curves = {}
    for k in keys:
        df_nb, prev = dca(y, preds[k][0])
        curves[k] = df_nb
    rr = y.mean()
    curves['全部筛查'] = pd.DataFrame(
        [{'阈概率': round(t, 3), '净收益': rr - (1 - rr) * (t / (1 - t))}
         for t in np.arange(0.01, 0.61, 0.01)])
    curves['不筛查'] = pd.DataFrame({'阈概率': np.arange(0.01, 0.61, 0.01), '净收益': 0.0})
    with pd.ExcelWriter(os.path.join(TAB, '表9_决策曲线数据.xlsx')) as w:
        for k, v in curves.items():
            v.to_excel(w, sheet_name=k[:28], index=False)

    with pd.ExcelWriter(os.path.join(TAB, '表6_机器学习模型性能.xlsx')) as w:
        perf.to_excel(w, sheet_name='表6a_模型性能', index=False)
        cmp.to_excel(w, sheet_name='表6b_DeLong比较', index=False)

    pd.concat([v.assign(策略=k) for k, v in curves.items()]).to_parquet(os.path.join(CACHE, 'dca.parquet'))
    np.save(os.path.join(CACHE, 'pred_test.npy'), np.vstack([preds[k][0] for k in keys]))
    pd.Series(keys).to_pickle(os.path.join(CACHE, 'model_names.pkl'))
    pd.Series(list(curves)).to_pickle(os.path.join(CACHE, 'dca_names.pkl'))
    pd.Series(y).to_pickle(os.path.join(CACHE, 'y_test.pkl'))

    print(perf.to_string(index=False))
    print()
    print(cmp.to_string(index=False))
    print()
    print('SHAP（行为清单模型）:')
    print(imp5[['排名', '特征', '条目释义', 'mean|SHAP|']].to_string(index=False))
    print()
    print('SHAP（仅睡眠三题模型）—— 哪条睡眠表现最具预警价值:')
    print(imp1[['排名', '特征', '条目释义', 'mean|SHAP|']].to_string(index=False))
    print()
    print('睡眠条目在全条目模型中的排名:')
    print(imp4[imp4['是否睡眠条目'] == '是'][['特征', '条目释义', '排名', 'mean|SHAP|']].to_string(index=False))
    print()
    print('校准:', calib.round(3).to_string(index=False))
    print()
    # DCA 关键阈值处净收益
    for k in keys:
        v = curves[k]
        s = v[(v['阈概率'].round(2).isin([0.05, 0.10, 0.20, 0.30]))]
        print(k, s['净收益'].round(4).tolist())


if __name__ == '__main__':
    main()
