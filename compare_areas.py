"""
Comparison of all areas and a joint rating for all billboards.

    python compare_areas.py --build   -> (re)build all master/panel files, then compare
    python compare_areas.py           -> compare (master/panel files must exist)

Outputs
    models/area_comparison.csv          -> one row per area (key figures)
    models/all_areas_rating.csv         -> one row per billboard (joint rating + price recommendation)
    models/price_response_by_area.csv   -> price effect pooled / per area / without area
    models/plots/area_comparison.pdf    -> plots
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

import price_model as pm
from get_data import decade_days

RANDOM_STATE = 42

# name in the files -> (display name, town name in the data, population (rounded,
# approx. 2023, only used as a rough size measure), city centre)
AREAS = {
    'hamburg':     ('Hamburg',     'Hamburg',     1_890_000, (53.5503, 9.9920)),
    'koeln':       ('Köln',        'Köln',        1_085_000, (50.9375, 6.9603)),
    'leipzig':     ('Leipzig',     'Leipzig',       616_000, (51.3397, 12.3731)),
    'chemnitz':    ('Chemnitz',    'Chemnitz',      249_000, (50.8357, 12.9292)),
    'oldenburg':   ('Oldenburg',   'Oldenburg (Oldb)',     172_000, (53.1435, 8.2146)),
    'goettingen':  ('Göttingen',   'Göttingen',     118_000, (51.5413, 9.9158)),
    'jena':        ('Jena',        'Jena',          111_000, (50.9271, 11.5892)),
    'bamberg':     ('Bamberg',     'Bamberg',        80_000, (49.8917, 10.8868)),
    'bayreuth':    ('Bayreuth',    'Bayreuth',       75_000, (49.9456, 11.5713)),
    'schweinfurt': ('Schweinfurt', 'Schweinfurt',    54_000, (50.0492, 10.2219)),
    'wetzlar':     ('Wetzlar',     'Wetzlar',        53_000, (50.5558, 8.5045)),
    'noerdlingen': ('Nördlingen',  'Nördlingen',     21_000, (48.8513, 10.4887)),
}
for key, (_, _, _, centre) in AREAS.items():
    pm.CENTRES.setdefault(key, centre)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_all(areas=AREAS):
    feats, slots, panels = [], [], []
    for area, (label, town, pop, _) in areas.items():
        master, panel = pm.load_data(area)
        f = pm.billboard_features(master, area)
        f['area'] = area
        f['area_label'] = label
        f['log_population'] = np.log(pop)
        f['in_core_town'] = (f['town'] == town).astype(int)
        f['id'] = f.index
        f.index = area + ':' + f.index.astype(str)
        feats.append(f)

        s = pm.slot_table(master, f.set_index('id').drop(columns=['area', 'area_label']))
        s['area'] = area
        s['key'] = area + ':' + s['id'].astype(str)
        slots.append(s)

        p = panel.copy()
        p['area'] = area
        p['key'] = area + ':' + p['id'].astype(str)
        panels.append(p)
    feat = pd.concat(feats)
    # restriction flags differ between areas -> fill missing flags with 0
    flag_cols = [c for c in feat.columns if c.startswith('no_')]
    feat[flag_cols] = feat[flag_cols].fillna(0).astype(int)
    slots = pd.concat(slots, ignore_index=True)
    slots[[c for c in slots.columns if c.startswith('no_')]] = \
        slots[[c for c in slots.columns if c.startswith('no_')]].fillna(0).astype(int)
    return feat, slots, pd.concat(panels, ignore_index=True)


def common_closed_decades(slots):
    """Decades with a final outcome in every area (fair comparison of sell-through)."""
    sets = [set(g['decade']) for _, g in slots.groupby('area')]
    return sorted(set.intersection(*sets))


# ---------------------------------------------------------------------------
# comparison table
# ---------------------------------------------------------------------------

def area_table(feat, slots, panel, decades):
    rows = []
    for area, f in feat.groupby('area'):
        label, town, pop, _ = AREAS[area]
        s = slots[(slots['area'] == area) & slots['decade'].isin(decades)]
        core = f[f['in_core_town'] == 1]
        p = panel[(panel['area'] == area) & (panel['available'] == 1) & panel['next_snap'].notna()
                  & (panel['days_to_next'] <= 14)]
        late = p[p['lead_days'] <= 35]
        rows.append({
            'area': label,
            'billboards': len(f),
            'billboards_core_town': len(core),
            'per_10k_inhabitants': len(core) / pop * 1e4,
            'share_gz': f['is_gz'].mean(),
            'share_lit': f['is_lit'].mean(),
            'median_price_day': f['price'].median(),
            'median_contacts': f['contacts'].median(),
            # prices are per day, a booking covers a decade -> TKP of a 10-day decade
            'median_tkp_decade': (f['price'] * 10 / f['contacts'] * 1000).median(),
            'median_n_within_500m': f['n_within_500m'].median(),
            'median_dist_nearest_m': f['dist_nearest_m'].median(),
            'median_restrictions': f['n_restrictions'].median(),
            'sell_through_common_decades': s['sold'].mean(),
            'share_booked_before_obs': s.loc[s['sold'] == 1, 'left_censored'].mean(),
            'weekly_booking_rate_last_5w': (late['event_booked'] / late['days_to_next'] * 7).mean(),
        })
    return pd.DataFrame(rows).set_index('area').sort_values('billboards', ascending=False)


# ---------------------------------------------------------------------------
# joint models
# ---------------------------------------------------------------------------

# never used as model inputs (identifiers, the price itself and derived model outputs)
BASE_EXCLUDE = {'price', 'log_price', 'name', 'town', 'plz', 'town_cat', 'area', 'area_label', 'id',
                'fair_price', 'log_price_ratio', 'fair_price_national', 'log_ratio_national',
                'fair_price_within', 'p_sold', 'rating_score', 'rating_class', 'rating_within_area'}


def _gbr():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=RANDOM_STATE)


def _gbc(cst=None):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                          monotonic_cst=cst, random_state=RANDOM_STATE)


def fair_price_national(feat):
    """
    Fair price WITHOUT the area identity, only with structural features
    (contacts, format, location in the city, density, city size).
    Out-of-fold predictions grouped by postal code; additionally a
    leave-one-area-out evaluation shows whether prices of a new city can be
    predicted.
    """
    # coordinates and neighbour prices would let the model recognise the city
    # and its local price level -> excluded for the national model
    local = {'lat', 'lon', 'nb_log_price', 'nb_log_tkp'}
    cols = [c for c in feat.columns if c not in BASE_EXCLUDE | local]
    x, y = feat[cols], feat['log_price']
    groups = feat['area'] + '_' + feat['plz'].fillna('na').astype(str)
    oof = np.zeros(len(feat))
    for tr, te in GroupKFold(5).split(x, y, groups):
        oof[te] = _gbr().fit(x.iloc[tr], y.iloc[tr]).predict(x.iloc[te])
    loao = np.zeros(len(feat))
    for area in feat['area'].unique():
        te = (feat['area'] == area).to_numpy()
        loao[te] = _gbr().fit(x[~te], y[~te]).predict(x[te])
    return cols, oof, loao


def fair_price_within(feat):
    """Fair price WITH area identity (area one-hot) -> price fairness within the city."""
    x = feat[[c for c in feat.columns if c not in BASE_EXCLUDE]].copy()
    x = x.join(pd.get_dummies(feat['area'], prefix='area').astype(int))
    y = feat['log_price']
    groups = feat['area'] + '_' + feat['plz'].fillna('na').astype(str)
    oof = np.zeros(len(feat))
    for tr, te in GroupKFold(5).split(x, y, groups):
        oof[te] = _gbr().fit(x.iloc[tr], y.iloc[tr]).predict(x.iloc[te])
    return oof


def sell_through_joint(slots, feat_cols):
    """
    P(sold) for all areas together (area as one-hot, decade and its length as features,
    monotone decreasing in the within-area price ratio). CV grouped by billboard;
    additionally leave-one-area-out.
    """
    cols = [c for c in feat_cols if c not in BASE_EXCLUDE] + ['decade', 'decade_days', 'log_price_ratio']
    x = slots[cols].copy()
    dummies = pd.get_dummies(slots['area'], prefix='area').astype(int)
    xa = x.join(dummies)
    cst = [(-1 if c == 'log_price_ratio' else 0) for c in xa.columns]
    y, groups = slots['sold'], slots['key']
    oof = np.zeros(len(slots))
    for tr, te in GroupKFold(5).split(xa, y, groups):
        oof[te] = _gbc(cst).fit(xa.iloc[tr], y.iloc[tr]).predict_proba(xa.iloc[te])[:, 1]
    # leave one area out (without area dummies)
    cst0 = [(-1 if c == 'log_price_ratio' else 0) for c in x.columns]
    loao = np.zeros(len(slots))
    for area in slots['area'].unique():
        te = (slots['area'] == area).to_numpy()
        loao[te] = _gbc(cst0).fit(x[~te], y[~te]).predict_proba(x[te])[:, 1]
    model = _gbc(cst).fit(xa, y)
    return model, list(xa.columns), oof, loao


def price_response_by_area(slots, feat_cols, n_boot=100):
    """
    Double/debiased ML estimate of the price effect (log-odds of a sale per
    log price ratio), pooled over all areas and per area.
    The nuisance models (P(sold | x) and E[log price ratio | x], x incl. area
    and decade) are fitted once out-of-fold on the pooled data; beta is then
    estimated (1) pooled, (2) per area and (3) leaving out one area at a time.
    Confidence intervals: cluster bootstrap over billboards.
    """
    s = slots.reset_index(drop=True)
    dummies = pd.get_dummies(s['area'], prefix='area').astype(int)
    x = s[[c for c in feat_cols if c not in BASE_EXCLUDE] + ['decade', 'decade_days']].join(dummies)
    y, d = s['sold'].to_numpy(), s['log_price_ratio'].to_numpy()
    q, e = np.zeros(len(s)), np.zeros(len(s))
    for tr, te in GroupKFold(5).split(x, y, s['key']):
        q[te] = _gbc().fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
        e[te] = _gbr().fit(x.iloc[tr], d[tr]).predict(x.iloc[te])
    q = np.clip(q, 1e-3, 1 - 1e-3)
    offset, res = np.log(q / (1 - q)), d - e

    def beta(idx):
        b = 0.0
        for _ in range(25):
            p = 1 / (1 + np.exp(-(offset[idx] + b * res[idx])))
            b += np.sum((y[idx] - p) * res[idx]) / np.sum(p * (1 - p) * res[idx] ** 2)
        return b

    rng = np.random.default_rng(RANDOM_STATE)
    keys = s['key'].to_numpy()

    def estimate(mask):
        idx = np.where(mask)[0]
        groups = pd.Series(idx).groupby(keys[idx]).apply(np.array)
        boot = [beta(np.concatenate(groups.sample(len(groups), replace=True,
                                                  random_state=int(rng.integers(1e9))).to_numpy()))
                for _ in range(n_boot)]
        return beta(idx), np.quantile(boot, 0.025), np.quantile(boot, 0.975)

    rows = {'pooled': (*estimate(np.ones(len(s), bool)), np.nan, np.nan, np.nan)}
    for area in s['area'].unique():
        m = (s['area'] == area).to_numpy()
        rows[AREAS[area][0]] = (*estimate(m), *estimate(~m))
    out = pd.DataFrame.from_dict(rows, orient='index', columns=[
        'beta', 'ci_low', 'ci_high', 'beta_without_area', 'ci_low_without', 'ci_high_without'])
    pbar = s['sold'].mean()
    out['elasticity_sell_through'] = out['beta'] * (1 - pbar)
    return out


# ---------------------------------------------------------------------------
# rating
# ---------------------------------------------------------------------------

def joint_rating(feat):
    """
    Score 0..100 per billboard (higher = better deal for an advertiser):
      60 % value: national fair price / price  (contacts, format, location and
                  city size adjusted price level)
      40 % demand: predicted sell-through relative to the own area
    The components are converted to percentiles over all billboards.
    Classes A (top 20 %) ... E (bottom 20 %).
    """
    value = -feat['log_ratio_national']
    demand = feat['p_sold'] - feat.groupby('area')['p_sold'].transform('mean')
    score = 0.6 * value.rank(pct=True) + 0.4 * demand.rank(pct=True)
    score = (score.rank(pct=True) * 100).round(1)
    cls = pd.cut(score, [-1, 20, 40, 60, 80, 101], labels=['E', 'D', 'C', 'B', 'A'])
    return score, cls


def recommend_prices_joint(feat, beta, ci_high, max_raise=0.20):
    """
    Conservative price recommendation per billboard, based on the pooled price
    response beta (log-odds of a sale per log price):
      * only if beta is significantly negative (ci_high < 0), otherwise none
      * billboards that are cheaper than their fair price within the area
        (ratio < 0.95) -> raise towards the fair price, at most +max_raise,
        and only if the expected revenue per slot increases
      * all other billboards -> keep the price. A price cut never pays off
        under the estimated (inelastic) demand, so expensive billboards with
        few bookings are only flagged.
    Expected effect: P_new = sigmoid(logit P + beta * log m), revenue change =
    m * P_new / P - 1.
    """
    price = feat['price'].to_numpy()
    ratio = np.exp(feat['log_price_ratio'].to_numpy())
    p = np.clip(feat['p_sold'].to_numpy(), 1e-3, 1 - 1e-3)
    m = np.ones(len(feat))
    if ci_high < 0:
        under = ratio < 0.95
        m[under] = np.minimum(1 / ratio[under], 1 + max_raise)
    p_new = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + beta * np.log(m))))
    rev = m * p_new / p - 1
    m = np.where(rev > 0, m, 1.0)
    p_new = np.where(m == 1, p, p_new)
    rev = np.where(m == 1, 0.0, rev)

    low_demand = p < feat.groupby('area')['p_sold'].transform(lambda v: v.quantile(0.25)).to_numpy()
    text = np.where(m > 1, 'Preis anheben (unter fairem Preis)',
                    np.where((ratio > 1.1) & low_demand,
                             'teuer und selten gebucht - Senkung lohnt laut Modell nicht',
                             'Preis beibehalten'))
    if ci_high >= 0:
        text = np.full(len(feat), 'keine Empfehlung (Preisreaktion nicht signifikant)')
    return pd.DataFrame({
        'recommended_price': np.round(price * m, 2),
        'recommended_change_pct': np.round((m - 1) * 100, 1),
        'p_sold_recommended': p_new,
        'revenue_change_pct': np.round(rev * 100, 1),
        'recommendation': text,
    }, index=feat.index)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def make_plots(table, feat, slots, city_index, out_pdf):
    order = table.index.tolist()
    with PdfPages(out_pdf) as pdf:
        fig, ax = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
        for a, (col, title) in zip(ax.flat, [
                ('billboards', 'Billboards'),
                ('per_10k_inhabitants', 'Billboards per 10k inhabitants (core town)'),
                ('median_price_day', 'Median price [EUR/day]'),
                ('median_tkp_decade', 'Median TKP per decade (10 days) [EUR / 1000 contacts]'),
                ('sell_through_common_decades', 'Sell-through (common closed decades)'),
                ('median_n_within_500m', 'Median billboards within 500 m')]):
            a.barh(order[::-1], table.loc[order[::-1], col])
            a.set_title(title)
            a.grid(axis='x', alpha=0.3)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        ci = city_index.loc[order]
        ax[0].barh(order[::-1], (np.exp(ci['price_index'][::-1]) - 1) * 100)
        ax[0].axvline(0, color='black', lw=1)
        ax[0].set_xlabel('price level vs. national fair price [%]')
        ax[0].set_title('Regional price premium (structure adjusted)')
        ax[1].scatter((np.exp(ci['price_index']) - 1) * 100, ci['sell_through'])
        for name, r in ci.iterrows():
            ax[1].annotate(name, ((np.exp(r['price_index']) - 1) * 100, r['sell_through']), fontsize=8)
        ax[1].set_xlabel('regional price premium [%]')
        ax[1].set_ylabel('sell-through (common decades)')
        ax[1].set_title('Price level vs. demand by area')
        pdf.savefig(fig); plt.close(fig)

        # density effects (within-area deviations)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
        d = feat.copy()
        d['dens_bin'] = pd.cut(d['n_within_500m'], [-1, 0, 2, 5, 10, 20, 40, 1000],
                               labels=['0', '1-2', '3-5', '6-10', '11-20', '21-40', '>40'])
        d['tkp_dev'] = np.log(d['price'] / d['contacts']) - \
            np.log(d['price'] / d['contacts']).groupby(d['area']).transform('mean')
        g = d.groupby('dens_bin', observed=True)['tkp_dev'].agg(['mean', 'size'])
        ax[0].bar(g.index.astype(str), (np.exp(g['mean']) - 1) * 100)
        ax[0].set_title('TKP vs. local density (deviation from area mean)')
        ax[0].set_xlabel('other billboards within 500 m')
        ax[0].set_ylabel('TKP difference [%]')
        s = slots.merge(d[['dens_bin']], left_on='key', right_index=True)
        s['dev'] = s['sold'] - s.groupby(['area', 'decade'])['sold'].transform('mean')
        g2 = s.groupby('dens_bin', observed=True)['dev'].mean()
        ax[1].bar(g2.index.astype(str), g2.values * 100)
        ax[1].set_title('Sell-through vs. local density (deviation)')
        ax[1].set_xlabel('other billboards within 500 m')
        ax[1].set_ylabel('percentage points')
        d['cb'] = pd.cut(d['dist_centre_km'], [0, 1, 2, 4, 7, 12, 100])
        s = slots.merge(d[['cb']], left_on='key', right_index=True)
        s['dev'] = s['sold'] - s.groupby(['area', 'decade'])['sold'].transform('mean')
        g3 = s.groupby('cb', observed=True)['dev'].mean()
        ax[2].bar(g3.index.astype(str), g3.values * 100)
        ax[2].set_title('Sell-through vs. distance to centre (deviation)')
        ax[2].set_xlabel('km')
        ax[2].tick_params(axis='x', rotation=30)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        ct = pd.crosstab(feat['area_label'], feat['rating_class'], normalize='index').loc[order]
        left = np.zeros(len(ct))
        for cls in ['A', 'B', 'C', 'D', 'E']:
            if cls in ct.columns:
                ax[0].barh(order[::-1], ct[cls].values[::-1], left=left[::-1], label=cls)
                left = left + ct[cls].values
        ax[0].legend(title='class', ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12))
        ax[0].set_xlabel('share of billboards')
        ax[0].set_title('Joint rating by area')
        ax[1].scatter(feat['contacts'], feat['price'], c=feat['rating_score'], cmap='RdYlGn', s=3)
        ax[1].set_xscale('log'); ax[1].set_yscale('log')
        ax[1].set_xlabel('contacts'); ax[1].set_ylabel('price [EUR/day]')
        ax[1].set_title('All billboards coloured by score (green = good deal)')
        pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------

def run():
    feat, slots, panel = load_all()
    print(f"{len(feat)} billboards, {len(slots)} slots with final outcome, {feat['area'].nunique()} areas")
    decades = common_closed_decades(slots)
    print(f"common closed decades: {decades}")

    table = area_table(feat, slots, panel, decades)

    # national fair price -> regional price premium
    cols, oof_nat, loao_nat = fair_price_national(feat)
    # the national fair price is predicted by models that never saw the own area
    # (leave-one-area-out): "what would this billboard cost in the other areas?"
    feat['fair_price_national'] = np.exp(loao_nat)
    feat['log_ratio_national'] = feat['log_price'] - loao_nat
    print("\n\033[92mNational fair price model\033[0m (no area identity)")
    print(f"R2 (CV by postal code) = {r2_score(feat['log_price'], oof_nat):.3f}, "
          f"R2 leave-one-area-out = {r2_score(feat['log_price'], loao_nat):.3f}")
    loao_r2 = {AREAS[a][0]: r2_score(g['log_price'], loao_nat[(feat['area'] == a).to_numpy()])
               for a, g in feat.groupby('area')}
    # within-area fair price
    oof_within = fair_price_within(feat)
    feat['fair_price_within'] = np.exp(oof_within)
    feat['log_price_ratio'] = feat['log_price'] - oof_within
    print(f"R2 with area identity = {r2_score(feat['log_price'], oof_within):.3f}")

    # regional price index: mean residual of the national model per area
    s_common = slots[slots['decade'].isin(decades)]
    city_index = pd.DataFrame({
        'price_index': feat.groupby('area_label')['log_ratio_national'].mean(),
        'sell_through': s_common.assign(l=s_common['area'].map(lambda a: AREAS[a][0]))
                                .groupby('l')['sold'].mean(),
        'r2_leave_area_out': pd.Series(loao_r2),
    })
    table = table.join(city_index.rename(columns={'sell_through': '_st'}).drop(columns='_st'))
    table['price_premium_pct'] = (np.exp(table['price_index']) - 1) * 100

    # joint sell-through
    slots = slots.merge(feat[['log_price_ratio']], left_on='key', right_index=True, how='left',
                        suffixes=('_old', ''))
    slots = slots.drop(columns=[c for c in slots.columns if c.endswith('_old')])
    st_model, st_cols, oof, loao = sell_through_joint(slots, list(feat.columns))
    slots['p_oof'] = oof
    print("\n\033[92mJoint sell-through model\033[0m")
    print(f"ROC-AUC (CV by billboard) = {roc_auc_score(slots['sold'], oof):.3f}, "
          f"Brier = {brier_score_loss(slots['sold'], oof):.4f} "
          f"(baseline {brier_score_loss(slots['sold'], np.full(len(slots), slots['sold'].mean())):.4f})")
    print(f"ROC-AUC leave-one-area-out = {roc_auc_score(slots['sold'], loao):.3f}")
    auc_area = {AREAS[a][0]: (roc_auc_score(g['sold'], g['p_oof']),
                              roc_auc_score(g['sold'], loao[g.index]))
                for a, g in slots.groupby('area') if g['sold'].nunique() == 2}
    table['auc_within'] = pd.Series({k: v[0] for k, v in auc_area.items()})
    table['auc_leave_area_out'] = pd.Series({k: v[1] for k, v in auc_area.items()})

    # price response, pooled and per area
    resp = price_response_by_area(slots, list(feat.columns))
    pooled = resp.loc['pooled']
    print("\n\033[92mPrice response (DML)\033[0m")
    print(f"pooled beta = {pooled['beta']:.3f} (95% CI {pooled['ci_low']:.3f} .. {pooled['ci_high']:.3f}), "
          f"elasticity of sell-through = {pooled['elasticity_sell_through']:.2f}")
    with pd.option_context('display.width', 200, 'display.precision', 3):
        print(resp.drop(index='pooled'))
    corr = np.corrcoef(city_index['price_index'], city_index['sell_through'])[0, 1]
    print(f"correlation regional price premium vs. sell-through across areas: {corr:.2f}")

    # P(sold) per billboard: average over the common closed decades
    preds = []
    dummies = pd.get_dummies(feat['area'], prefix='area').astype(int)
    for dec in decades:
        x = feat.join(dummies).copy()
        x['decade'] = dec
        x['decade_days'] = decade_days(dec)
        for c in st_cols:
            if c not in x.columns:
                x[c] = 0
        preds.append(st_model.predict_proba(x[st_cols])[:, 1])
    feat['p_sold'] = np.mean(preds, axis=0)

    feat['rating_score'], feat['rating_class'] = joint_rating(feat)
    feat['rating_within_area'] = [pm.rating_label(np.exp(r), p)
                                  for r, p in zip(feat['log_price_ratio'], feat['p_sold'])]

    rec = recommend_prices_joint(feat, pooled['beta'], pooled['ci_high'])
    feat = feat.join(rec)
    print("\n\033[92mPrice recommendation\033[0m (pooled beta, conservative)")
    print(feat['recommendation'].value_counts().to_string())
    raised = feat['recommended_change_pct'] > 0
    if raised.any():
        print(f"median raise {feat.loc[raised, 'recommended_change_pct'].median():.1f} %, "
              f"median expected revenue change {feat.loc[raised, 'revenue_change_pct'].median():+.1f} %")

    print("\n\033[92mArea comparison\033[0m")
    show = ['billboards', 'per_10k_inhabitants', 'median_price_day', 'median_tkp_decade', 'median_n_within_500m',
            'sell_through_common_decades', 'price_premium_pct', 'r2_leave_area_out', 'auc_leave_area_out']
    with pd.option_context('display.width', 200, 'display.max_columns', 20, 'display.precision', 3):
        print(table[show])
        print(pd.crosstab(feat['area_label'], feat['rating_class'], normalize='index').round(2))

    import os
    os.makedirs('models/plots', exist_ok=True)
    resp.round(4).to_csv('models/price_response_by_area.csv', sep=';', decimal=',', encoding='utf-8-sig')
    table.insert(0, 'area_key', [next(k for k, v in AREAS.items() if v[0] == lbl) for lbl in table.index])
    table.round(4).to_csv('models/area_comparison.csv', sep=';', decimal=',', encoding='utf-8-sig')
    out = feat[['area', 'area_label', 'id', 'name', 'town', 'lat', 'lon', 'contacts', 'is_gz', 'is_lit',
                'n_within_500m', 'dist_centre_km', 'price', 'fair_price_national', 'fair_price_within',
                'p_sold', 'rating_score', 'rating_class', 'rating_within_area',
                'recommended_price', 'recommended_change_pct', 'p_sold_recommended',
                'revenue_change_pct', 'recommendation']].copy()
    out['tkp_decade_10d'] = out['price'] * 10 / out['contacts'] * 1000
    out['tkp_decade_11d'] = out['price'] * 11 / out['contacts'] * 1000
    out = out.round(4).sort_values('rating_score', ascending=False)
    out.to_csv('models/all_areas_rating.csv', sep=';', decimal=',', encoding='utf-8-sig', index=False)
    make_plots(table, feat, slots, city_index, 'models/plots/area_comparison.pdf')
    print("\nResults: models/area_comparison.csv, models/all_areas_rating.csv, "
          "models/price_response_by_area.csv, "
          "models/plots/area_comparison.pdf")
    return table, feat, slots, resp


def build_all(areas=AREAS):
    """(Re)build master and panel files for all areas from their snapshots."""
    from get_data import build_panel
    for area in areas:
        print(f"\n=== {area} ===")
        build_panel(area)


if __name__ == '__main__':
    import sys
    if '--build' in sys.argv:
        build_all()
    run()
