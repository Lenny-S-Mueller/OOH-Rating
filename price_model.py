"""
Price rating for OOH billboards.

Pipeline (run ``python price_model.py hamburg``):

1. Billboard features   -> contacts, type, lighting, location, restrictions and
                           neighbourhood features (BallTree, haversine).
2. Fair price model     -> hedonic model log(price) ~ features (without price).
                           Out-of-fold predictions give the "fair price" and the
                           price ratio = price / fair price.
3. Sell-through model   -> P(slot sold | features, price ratio) on all slots
                           with a final outcome (sold / unsold).
4. Price response       -> double/debiased ML: how much does P(sold) change
                           with the part of the price that is not explained by
                           the features (log price ratio)?
5. Booking hazard       -> P(booking until next snapshot | slot still free,
                           lead time, features) from the panel dataset.
                           Gives the expected sell-through of open slots.
6. Optimal price        -> maximise expected revenue per booking
                           m * price * decade_days * P(sold | m)
                           over price multipliers m (limited range).

Prices are given per day, but a billboard is always booked for a whole decade
(odd decades 11 days, even decades 10 days, see get_data.decade_days). The
price per day is the same for both, so an 11-day decade costs 10 % more. The
decade length is a feature of the sell-through and hazard models, revenues
are per booking (EUR per decade).

Requires the new master and panel files (get_data.build_panel(name)).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree

from get_data import decade_days

RANDOM_STATE = 42
EARTH_RADIUS_M = 6_371_000
N_FOLDS = 5
# price multipliers that are evaluated for the recommendation
MULTIPLIERS = np.round(np.arange(0.70, 1.301, 0.025), 3)
# reference points for the distance to the city centre
CENTRES = {
    'hamburg': (53.5503, 9.9920),
    'koeln': (50.9375, 6.9603),
    'leipzig': (51.3397, 12.3731),
    'chemnitz': (50.8357, 12.9292),
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_data(area: str):
    master = pd.read_parquet(f"datasets/{area}_master.parquet.gzip")
    if 'first_seen' not in master.columns:
        raise ValueError("Old master format. Run get_data.build_panel(area) first.")
    panel = pd.read_parquet(f"datasets/prepared_data/{area}_panel.parquet.gzip")
    # panel files built before decade_days existed
    panel['decade_days'] = decade_days(panel['decade'])
    return master, panel


def billboard_features(master: pd.DataFrame, area: str) -> pd.DataFrame:
    """One row per billboard with static and neighbourhood features."""
    b = master.sort_values('last_checked').groupby('id').last()
    loc = b['location']
    feat = pd.DataFrame(index=b.index)
    feat['lat'] = loc.apply(lambda x: x.get('latitude') if isinstance(x, dict) else np.nan).astype(float)
    feat['lon'] = loc.apply(lambda x: x.get('longitude') if isinstance(x, dict) else np.nan).astype(float)
    feat['plz'] = loc.apply(lambda x: x.get('postalCode') if isinstance(x, dict) else None)
    feat['price'] = b['price'].astype(float)
    feat['contacts'] = b['contacts'].astype(float)
    feat['log_contacts'] = np.log(feat['contacts'])
    feat['log_price'] = np.log(feat['price'])
    feat['is_gz'] = (b['type'] == 'GZ').astype(int)
    feat['is_lit'] = (b['lighting'] == 'B').astype(int)
    feat['name'] = b['name']
    feat['town'] = b['town']
    town_counts = feat['town'].value_counts()
    feat['town_cat'] = feat['town'].where(feat['town'].map(town_counts) >= 50, 'other')

    # simple text flags from the location name
    name = feat['name'].fillna('').str.lower()
    feat['at_station'] = name.str.contains(r'bf|bahnhof|bstg|s-bahn|u-bahn|akn', regex=True).astype(int)
    feat['at_retail'] = name.str.contains(r'pp |parkpl|ekz|famila|penny|lidl|aldi|rewe|edeka|kaufland|netto|markt', regex=True).astype(int)
    feat['at_federal_road'] = name.str.contains(r'\(b ?\d', regex=True).astype(int)

    # product restrictions
    restr = b['notAllowed'].apply(lambda x: list(x) if x is not None and not isinstance(x, float) else [])
    feat['n_restrictions'] = restr.apply(len)
    top = pd.Series([r for lst in restr for r in lst]).value_counts()
    for cat in top[top >= 30].index:
        col = 'no_' + ''.join(ch for ch in cat.lower() if ch.isalnum())[:15]
        feat[col] = restr.apply(lambda lst, c=cat: int(c in lst))

    # billboards with a later booking cut-off (one additional decade visible)
    first_decade = master.groupby('id')['decade'].min()
    feat['late_cutoff'] = (first_decade.reindex(feat.index) < first_decade.median()).astype(int)

    # neighbourhood
    coords = np.radians(feat[['lat', 'lon']].to_numpy())
    tree = BallTree(coords, metric='haversine')
    for r in [100, 250, 500, 1000]:
        feat[f'n_within_{r}m'] = tree.query_radius(coords, r=r / EARTH_RADIUS_M, count_only=True) - 1
    dist, ind = tree.query(coords, k=11)
    dist, ind = dist[:, 1:] * EARTH_RADIUS_M, ind[:, 1:]
    feat['dist_nearest_m'] = dist[:, 0]
    w = 1 / (1 + dist / 100)
    feat['nb_log_contacts'] = (w * feat['log_contacts'].to_numpy()[ind]).sum(1) / w.sum(1)
    feat['nb_log_price'] = (w * feat['log_price'].to_numpy()[ind]).sum(1) / w.sum(1)
    feat['nb_log_tkp'] = feat['nb_log_price'] - feat['nb_log_contacts']
    centre = CENTRES.get(area, (feat['lat'].median(), feat['lon'].median()))
    feat['dist_centre_km'] = BallTree(np.radians([centre]), metric='haversine').query(
        coords, k=1)[0][:, 0] * EARTH_RADIUS_M / 1000
    return feat


FAIR_PRICE_FEATURES_EXCLUDE = {'price', 'log_price', 'name', 'town', 'plz', 'town_cat'}


def _fair_price_columns(feat):
    return [c for c in feat.columns if c not in FAIR_PRICE_FEATURES_EXCLUDE]


def fair_price_model(feat: pd.DataFrame):
    """
    Hedonic model of the list price. Groups for the cross validation are the
    postal codes, so a billboard is never predicted from its direct neighbours
    in the training folds only.
    """
    cols = _fair_price_columns(feat)
    x, y = feat[cols], feat['log_price']
    groups = feat['plz'].fillna('na')
    oof = np.zeros(len(feat))
    for tr, te in GroupKFold(N_FOLDS).split(x, y, groups):
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                          min_samples_leaf=15, random_state=RANDOM_STATE)
        m.fit(x.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(x.iloc[te])
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                          min_samples_leaf=15, random_state=RANDOM_STATE)
    model.fit(x, y)
    metrics = {
        'r2_log_price': r2_score(y, oof),
        'mae_eur': mean_absolute_error(np.exp(y), np.exp(oof)),
        'mape': np.mean(np.abs(np.exp(oof) / np.exp(y) - 1)),
    }
    return model, cols, oof, metrics


# ---------------------------------------------------------------------------
# sell-through
# ---------------------------------------------------------------------------

def slot_table(master, feat):
    """
    All slots with a final outcome: unsold (2) or booked (1) AND no longer in
    the offer (closed_at set), restricted to decades whose booking window has
    closed. Booked slots of decades that are still open must not be used,
    otherwise only the positive outcomes of these decades are seen.
    """
    closed_decades = master.loc[master['booked'] == 2, 'decade'].unique()
    final = (((master['booked'] == 2) | ((master['booked'] == 1) & master['closed_at'].notna()))
             & master['decade'].isin(closed_decades))
    s = master[final][['id', 'decade', 'termin', 'booked',
                                               'left_censored', 'price_at_booking',
                                               'price_first', 'price']].copy()
    s['sold'] = (s['booked'] == 1).astype(int)
    s['decade_days'] = decade_days(s['decade'])
    s['price_booking'] = s['price'] * s['decade_days']
    s['termin_month'] = pd.to_datetime(s['termin']).dt.month
    s = s.join(feat.drop(columns=['price']), on='id')
    return s


def _sell_columns(feat_cols):
    # log_price is excluded on purpose: the price enters only via the price ratio
    exclude = {'price', 'log_price', 'name', 'town', 'plz', 'town_cat', 'fair_price', 'log_price_ratio'}
    return [c for c in feat_cols if c not in exclude] + ['decade', 'decade_days']


def sell_through_model(slots, feat_cols):
    """
    P(sold) with gradient boosting; monotone (decreasing) in the log price
    ratio. Cross validation grouped by billboard.
    """
    cols = _sell_columns(feat_cols) + ['log_price_ratio']
    x, y, groups = slots[cols], slots['sold'], slots['id']
    cst = [(-1 if c == 'log_price_ratio' else 0) for c in cols]
    oof = np.zeros(len(slots))
    for tr, te in GroupKFold(N_FOLDS).split(x, y, groups):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                           monotonic_cst=cst, random_state=RANDOM_STATE)
        m.fit(x.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(x.iloc[te])[:, 1]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                           monotonic_cst=cst, random_state=RANDOM_STATE)
    model.fit(x, y)
    metrics = {
        'roc_auc': roc_auc_score(y, oof),
        'pr_auc': average_precision_score(y, oof),
        'brier': brier_score_loss(y, oof),
        'brier_baseline': brier_score_loss(y, np.full(len(y), y.mean())),
        'base_rate': y.mean(),
    }
    return model, cols, oof, metrics


def price_response(slots, feat_cols):
    """
    Double/debiased ML estimate of the effect of the log price ratio on the
    log-odds of a sale.
      1. q(x)  = P(sold | x)          (without price information, out-of-fold)
      2. d     = log price ratio      (already residualised by the fair price model)
         e(x)  = E[d | x]             (out-of-fold) -> d_res = d - e(x)
      3. logistic regression sold ~ offset(logit q(x)) + beta * d_res
    beta < 0 means: a higher price than the fair price lowers the chance of a sale.
    The standard error is obtained with a cluster bootstrap over billboards.
    """
    cols = _sell_columns(feat_cols)
    x, y, d, groups = slots[cols], slots['sold'].to_numpy(), slots['log_price_ratio'].to_numpy(), slots['id']
    q = np.zeros(len(slots))
    e = np.zeros(len(slots))
    for tr, te in GroupKFold(N_FOLDS).split(x, y, groups):
        c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                           random_state=RANDOM_STATE).fit(x.iloc[tr], y[tr])
        q[te] = c.predict_proba(x.iloc[te])[:, 1]
        r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                          random_state=RANDOM_STATE).fit(x.iloc[tr], d[tr])
        e[te] = r.predict(x.iloc[te])
    q = np.clip(q, 1e-3, 1 - 1e-3)
    offset = np.log(q / (1 - q))
    d_res = d - e

    def fit_beta(idx):
        # Newton iterations for a 1-parameter logistic model with offset
        beta = 0.0
        for _ in range(25):
            p = 1 / (1 + np.exp(-(offset[idx] + beta * d_res[idx])))
            grad = np.sum((y[idx] - p) * d_res[idx])
            hess = np.sum(p * (1 - p) * d_res[idx] ** 2)
            beta += grad / hess
        return beta

    all_idx = np.arange(len(slots))
    beta = fit_beta(all_idx)
    rng = np.random.default_rng(RANDOM_STATE)
    ids = groups.unique()
    pos = groups.groupby(groups).indices
    boot = []
    for _ in range(200):
        sample = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([pos[i] for i in sample])
        boot.append(fit_beta(idx))
    boot = np.array(boot)

    # naive comparison: logistic regression with raw log price ratio, no controls
    naive = LogisticRegression().fit(d.reshape(-1, 1), y).coef_[0, 0]
    return {
        'beta': beta,
        'beta_se': boot.std(),
        'beta_ci95': (np.quantile(boot, 0.025), np.quantile(boot, 0.975)),
        'beta_naive': naive,
        'sd_price_residual': d_res.std(),
        'q_oof': q,
    }


# ---------------------------------------------------------------------------
# booking hazard (panel)
# ---------------------------------------------------------------------------

def hazard_model(panel, feat, ratio):
    """
    P(slot is booked until the next snapshot | free now). Only intervals of at
    most 14 days are used.
    """
    h = panel[(panel['available'] == 1) & panel['next_snap'].notna() & (panel['days_to_next'] <= 14)].copy()
    h = h.join(feat[['log_contacts', 'is_gz', 'is_lit', 'dist_centre_km', 'n_within_250m',
                     'nb_log_tkp', 'n_restrictions', 'late_cutoff']], on='id')
    h['log_price_ratio'] = h['id'].map(ratio)
    cols = ['lead_days', 'days_to_next', 'decade', 'decade_days', 'log_contacts', 'is_gz', 'is_lit', 'dist_centre_km',
            'n_within_250m', 'nb_log_tkp', 'n_restrictions', 'late_cutoff', 'log_price_ratio']
    cst = [(-1 if c == 'log_price_ratio' else 1 if c == 'days_to_next' else 0) for c in cols]
    x, y, groups = h[cols], h['event_booked'], h['id']
    oof = np.zeros(len(h))
    for tr, te in GroupKFold(N_FOLDS).split(x, y, groups):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                           monotonic_cst=cst, random_state=RANDOM_STATE)
        m.fit(x.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(x.iloc[te])[:, 1]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                           monotonic_cst=cst, random_state=RANDOM_STATE).fit(x, y)
    metrics = {'roc_auc': roc_auc_score(y, oof), 'pr_auc': average_precision_score(y, oof),
               'event_rate': y.mean(), 'n_intervals': len(h)}
    return model, cols, h.assign(p_oof=oof), metrics


def expected_sellthrough_open(master, panel, feat, ratio, hz_model, hz_cols, cutoff_days=21, step=7):
    """
    For slots that are still open: P(sold before the booking window closes)
    = 1 - prod_k (1 - h_k) over 7-day steps from the current lead time to the
    cut-off.
    """
    last_snap = panel['snap'].max()
    open_slots = panel[(panel['snap'] == last_snap) & (panel['available'] == 1)].copy()
    open_slots = open_slots.join(feat[[c for c in hz_cols if c in feat.columns]], on='id')
    open_slots['log_price_ratio'] = open_slots['id'].map(ratio)
    p_free = np.ones(len(open_slots))
    lead = open_slots['lead_days'].to_numpy().astype(float)
    while True:
        active = lead > cutoff_days
        if not active.any():
            break
        xx = open_slots[hz_cols].copy()
        xx['lead_days'] = lead
        xx['days_to_next'] = np.minimum(step, lead - cutoff_days)
        h = hz_model.predict_proba(xx)[:, 1]
        p_free = np.where(active, p_free * (1 - h), p_free)
        lead = lead - step
    open_slots['p_sold_eventually'] = 1 - p_free
    return open_slots


# ---------------------------------------------------------------------------
# recommendation
# ---------------------------------------------------------------------------

def recommend_prices(feat, slots_model, slots_cols, beta, decades, ratio_bounds):
    """
    Expected revenue per booking (EUR per decade), averaged over the given
    decades: R(m) = m * price * decade_days * P(sold | m).
    P(sold | m) = sigmoid(logit P0 + beta * log m), with P0 from the
    sell-through model at the current price (per decade). The new log price ratio is kept
    within the observed range (ratio_bounds) to avoid extrapolation.
    """
    p_dec = []
    base = feat.copy()
    for dec in decades:
        x = base.copy()
        x['decade'] = dec
        x['decade_days'] = decade_days(dec)
        x['termin_month'] = 0
        p_dec.append(slots_model.predict_proba(x[slots_cols])[:, 1])
    p_dec = np.clip(np.array(p_dec), 1e-3, 1 - 1e-3)       # decades x billboards
    logit_dec = np.log(p_dec / (1 - p_dec))
    days = decade_days(np.asarray(decades))[:, None]
    price = feat['price'].to_numpy()

    def sold_and_revenue(m):
        p = 1 / (1 + np.exp(-(logit_dec + beta * np.log(m))))
        return p.mean(axis=0), (m * price * days * p).mean(axis=0)

    lo, hi = ratio_bounds
    p0, rev_now = sold_and_revenue(np.ones(len(feat)))
    best_m = np.ones(len(feat))
    best_rev = rev_now.copy()
    for m in MULTIPLIERS:
        new_ratio = feat['log_price_ratio'].to_numpy() + np.log(m)
        allowed = (new_ratio >= lo) & (new_ratio <= hi)
        _, rev = sold_and_revenue(np.full(len(feat), m))
        better = allowed & (rev > best_rev + 1e-9)
        best_m = np.where(better, m, best_m)
        best_rev = np.where(better, rev, best_rev)
    p_best, _ = sold_and_revenue(best_m)
    return pd.DataFrame({
        'p_sold_now': p0,
        'exp_revenue_now': rev_now,
        'recommended_multiplier': best_m,
        'recommended_price': best_m * feat['price'].to_numpy(),
        'p_sold_recommended': p_best,
        'exp_revenue_recommended': best_rev,
    }, index=feat.index)


def rating_label(ratio, p_sold):
    if ratio < 0.9 and p_sold >= 0.5:
        return 'unterbewertet (guenstig & gefragt)'
    if ratio < 0.9:
        return 'guenstig'
    if ratio > 1.1 and p_sold < 0.25:
        return 'ueberteuert (teuer & schwer verkaeuflich)'
    if ratio > 1.1:
        return 'teuer'
    return 'fair'


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def make_plots(area, feat, slots, hz, resp, out_pdf):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out_pdf) as pdf:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
        ax[0].scatter(feat['fair_price'], feat['price'], s=4, alpha=0.4)
        lim = [feat['price'].min(), feat['price'].max()]
        ax[0].plot(lim, lim, color='black', lw=1)
        ax[0].set_xlabel('fair price (out-of-fold) [EUR/day]')
        ax[0].set_ylabel('list price [EUR/day]')
        ax[0].set_title('Hedonic price model')
        sc = ax[1].scatter(feat['lon'], feat['lat'], c=np.clip(feat['log_price_ratio'], -0.4, 0.4),
                           cmap='coolwarm', s=4)
        fig.colorbar(sc, ax=ax[1], label='log(price / fair price)')
        ax[1].set_title('Price ratio by location (red = expensive)')
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
        b = pd.qcut(slots['log_price_ratio'], 10)
        g = slots.groupby(b, observed=True).agg(r=('log_price_ratio', 'mean'), sold=('sold', 'mean'),
                                                pred=('p_oof', 'mean'), q=('q_oof', 'mean'))
        ax[0].plot(np.exp(g['r']), g['sold'], 'o-', label='observed')
        ax[0].plot(np.exp(g['r']), g['q'], 's--', label='expected without price info')
        ax[0].set_xlabel('price / fair price (decile mean)')
        ax[0].set_ylabel('share sold')
        ax[0].set_title(f"Sell-through vs price ratio, beta = {resp['beta']:.2f}")
        ax[0].legend()
        cb = pd.qcut(slots['p_oof'], 10, duplicates='drop')
        c = slots.groupby(cb, observed=True).agg(pred=('p_oof', 'mean'), obs=('sold', 'mean'))
        ax[1].plot(c['pred'], c['obs'], 'o-')
        ax[1].plot([0, 1], [0, 1], color='black', lw=1)
        ax[1].set_xlabel('predicted P(sold)')
        ax[1].set_ylabel('observed share sold')
        ax[1].set_title('Calibration sell-through model (out-of-fold)')
        lb = pd.cut(hz['lead_days'], [0, 20, 30, 40, 50, 60, 80, 100, 130])
        hh = hz.assign(rate=hz['event_booked'] / hz['days_to_next'] * 7).groupby(lb, observed=True)['rate'].mean()
        ax[2].bar([str(i) for i in hh.index], hh.values)
        ax[2].set_xlabel('lead time [days]')
        ax[2].set_ylabel('bookings per free slot and week')
        ax[2].set_title('Booking hazard by lead time')
        ax[2].tick_params(axis='x', rotation=45)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        ax[0].hist(feat['recommended_multiplier'], bins=MULTIPLIERS - 0.0125)
        ax[0].set_xlabel('recommended price multiplier')
        ax[0].set_ylabel('billboards')
        lab = feat['rating'].value_counts()
        ax[1].barh(lab.index, lab.values)
        ax[1].set_title('Rating')
        pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------

def run(area: str = 'hamburg', beta: float | None = None):
    """
    area : str -> area with master and panel file
    beta : float -> optional assumed price response (log-odds per log price);
                    overrides the estimate, e.g. for scenario calculations
    """
    master, panel = load_data(area)
    print(f"\033[95m{area}\033[0m: {master['id'].nunique()} billboards, {len(panel)} panel rows")

    feat = billboard_features(master, area)

    fp_model, fp_cols, fp_oof, fp_metrics = fair_price_model(feat)
    feat['fair_price'] = np.exp(fp_oof)
    feat['log_price_ratio'] = feat['log_price'] - fp_oof
    print("\n\033[92mFair price model\033[0m (CV grouped by postal code)")
    print(f"R2(log price) = {fp_metrics['r2_log_price']:.3f}, MAE = {fp_metrics['mae_eur']:.2f} EUR/day, "
          f"MAPE = {fp_metrics['mape']:.1%}")

    slots = slot_table(master, feat)
    st_model, st_cols, st_oof, st_metrics = sell_through_model(slots, list(feat.columns))
    slots['p_oof'] = st_oof
    print("\n\033[92mSell-through model\033[0m (CV grouped by billboard)")
    print(f"{len(slots)} slots with final outcome, base rate {st_metrics['base_rate']:.1%}")
    print(f"ROC-AUC = {st_metrics['roc_auc']:.3f}, PR-AUC = {st_metrics['pr_auc']:.3f}, "
          f"Brier = {st_metrics['brier']:.4f} (baseline {st_metrics['brier_baseline']:.4f})")

    resp = price_response(slots, list(feat.columns))
    slots['q_oof'] = resp['q_oof']
    pbar = slots['sold'].mean()
    elasticity = resp['beta'] * (1 - pbar)
    print("\n\033[92mPrice response (DML)\033[0m")
    print(f"beta = {resp['beta']:.3f} +- {resp['beta_se']:.3f} "
          f"(95% CI {resp['beta_ci95'][0]:.3f} .. {resp['beta_ci95'][1]:.3f}), naive beta = {resp['beta_naive']:.3f}")
    print(f"-> elasticity of P(sold) at the mean: {elasticity:.2f} "
          f"(+10% price -> {elasticity * 10:+.1f}% relative change of sell-through)")

    hz_model, hz_cols, hz, hz_metrics = hazard_model(panel, feat, feat['log_price_ratio'])
    print("\n\033[92mBooking hazard model\033[0m (panel, CV grouped by billboard)")
    print(f"{hz_metrics['n_intervals']} intervals, event rate {hz_metrics['event_rate']:.2%}, "
          f"ROC-AUC = {hz_metrics['roc_auc']:.3f}, PR-AUC = {hz_metrics['pr_auc']:.3f}")

    open_slots = expected_sellthrough_open(master, panel, feat, feat['log_price_ratio'], hz_model, hz_cols)
    feat['p_open_slots_sold'] = open_slots.groupby('id')['p_sold_eventually'].mean()

    # price recommendation; only if the price effect is negative and significant
    if beta is not None:
        print(f"\n\033[93mUsing assumed beta = {beta} for the recommendation (scenario).\033[0m")
        beta_use = beta
    elif resp['beta_ci95'][1] >= 0:
        print("\n\033[93mPrice effect not significantly negative -> no price changes recommended, "
              "only the rating is reported.\033[0m")
        beta_use = None
    else:
        beta_use = resp['beta']
    bounds = tuple(np.quantile(feat['log_price_ratio'], [0.05, 0.95]))
    # P(sold) is averaged over the decades with known outcome (no extrapolation
    # of the seasonal decade effect to future decades)
    train_decades = sorted(slots['decade'].unique())
    if beta_use is not None:
        rec = recommend_prices(feat, st_model, st_cols, beta_use, train_decades, bounds)
    else:
        rec = recommend_prices(feat, st_model, st_cols, 0.0, train_decades, (0, 0))
    feat = feat.join(rec)
    feat['rating'] = [rating_label(np.exp(r), p) for r, p in zip(feat['log_price_ratio'], feat['p_sold_now'])]

    uplift = feat['exp_revenue_recommended'].sum() / feat['exp_revenue_now'].sum() - 1
    print("\n\033[92mRecommendation\033[0m")
    print(feat['rating'].value_counts().to_string())
    print(f"price up: {(feat['recommended_multiplier'] > 1).sum()}, down: {(feat['recommended_multiplier'] < 1).sum()}, "
          f"unchanged: {(feat['recommended_multiplier'] == 1).sum()}")
    print(f"expected revenue uplift (model based): {uplift:+.1%}")

    os.makedirs('models/plots', exist_ok=True)
    feat['tkp_decade_10d'] = feat['price'] * 10 / feat['contacts'] * 1000
    feat['tkp_decade_11d'] = feat['price'] * 11 / feat['contacts'] * 1000
    out_cols = ['name', 'town', 'lat', 'lon', 'contacts', 'is_gz', 'is_lit', 'price', 'fair_price',
                'tkp_decade_10d', 'tkp_decade_11d',
                'log_price_ratio', 'p_sold_now', 'p_open_slots_sold', 'recommended_multiplier',
                'recommended_price', 'p_sold_recommended', 'exp_revenue_now', 'exp_revenue_recommended',
                'rating']
    out = feat[out_cols].copy()
    out['price_ratio'] = np.exp(out.pop('log_price_ratio'))
    out = out.round(4).sort_values('price_ratio')
    out.to_csv(f"models/{area}_price_rating.csv", sep=';', decimal=',', encoding='utf-8-sig')
    make_plots(area, feat, slots, hz, resp, f"models/plots/{area}_price_model.pdf")
    print(f"\nResults: models/{area}_price_rating.csv, plots: models/plots/{area}_price_model.pdf")

    summary = {'fair_price': fp_metrics, 'sell_through': st_metrics,
               'price_response': {k: v for k, v in resp.items() if k != 'q_oof'},
               'elasticity': elasticity, 'hazard': hz_metrics, 'uplift': uplift}
    return feat, slots, summary


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'hamburg',
        float(sys.argv[2]) if len(sys.argv) > 2 else None)
