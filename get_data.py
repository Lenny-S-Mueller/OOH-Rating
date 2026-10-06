"""
All the functions for acquiring data for specified regions and preparing them for further processing
"""
import json
import os
from datetime import datetime, timedelta
import datetime as dt
import numpy as np
import requests
from tqdm import tqdm
import pandas as pd
import geopandas as gp

def datum(dec):
    """
    Get the date for a specified decade as done in the crossvertise website
    dec : str -> decade
    """
    decades = [1]
    days = [2]
    for i in range(34):
        if (-1)**i == 1:
            decades.append(decades[-1] + 1)
            days.append(days[-1] + 11)
        else:
            decades.append(decades[-1] + 1)
            days.append(days[-1] + 10)
    dec_days = {}
    for i, elem in enumerate(decades):
        dec_days[elem] = days[i]
    day = dec_days[dec]
    return str((datetime(2026, 1, 1) + timedelta(days = day - 1)).date())


def decade_days(dec):
    """
    Length of a decade in days (consistent with datum): odd decades have
    11 days, even decades 10 days. Prices are given per day, a booking always
    covers the whole decade -> price per booking = price * decade_days.
    dec : int or array -> decade(s)
    """
    return np.where(np.asarray(dec).astype(int) % 2 == 1, 11, 10)


def tkp_decade(price, contacts, dec):
    """
    TKP (price per 1000 contacts) of a whole decade. ``price`` is the price
    per day, ``contacts`` the contacts of the billboard as given by the source
    (per booking period); price / contacts * 1000 alone is the TKP per day.
    """
    contacts = np.asarray(contacts, dtype=float)
    return np.asarray(price, dtype=float) * decade_days(dec) / np.where(contacts > 0, contacts, np.nan) * 1000

def find_mask(master_df, new_df):
    """
    Find all newly booked entries in the new dataframe that are not yet updated
    to the master-dataframe
    master_df : DataFrame -> master-dataframe
    new_df : DataFrame -> new dataframe
    """

    master_df["key"] = (
    master_df["id"].astype(str) + "_" +
    master_df["decade"].astype(str)
    )

    new_df["key"] = (
        new_df["id"].astype(str) + "_" +
        new_df["decade"].astype(str)
    )

    new_keys = new_df.loc[
        new_df["booked"] == 1,
        "key"
    ]

    new_keys = set(new_keys)

    mask = master_df["key"].isin(new_keys)

    mask_new = mask & (master_df["booked"] == 0)

    master_df.drop(columns="key", inplace=True)
    new_df.drop(columns="key", inplace=True)

    return mask_new


def add_region(neLat, neLng, swLat, swLng, name : str, replace = False):
    """
    Add a region to the list of areas stored in 'datasets/areas.json'
    neLat : float -> northern latitude
    neLng : float -> eastern longitude
    swLat : float -> southern latitude
    swLng : float -> western longitude
    name : str -> name of the region to be added
    """

    with open("datasets/areas.json", 'r') as f:

        areas = json.load(f)

    if name.lower() in areas.keys():

        print(f"Area already found: {name.lower()}")
        print(areas[name])
        print("Your coordinates:")
        print(f"'neLat': {neLat}, 'neLng': {neLng}, 'swLat': {swLat}, 'swLng': {swLng}")

        if replace is True:

            overWrite = 'y'

        else:

            overWrite = input("Replace entry? [y/n]")


        if overWrite == 'y':

            areas[name] = {
                "neLng": neLng,
                "swLat": swLat,
                "neLat": neLat,
                "swLng": swLng
                }

            with open("datasets/areas.json", 'w') as f:

                json.dump(areas, f, indent=4, sort_keys=True, ensure_ascii=False)

            return print("Replaced entry!")

        elif overWrite == 'n':

            return print("Not replaced!")



        else:

            return print("Error: please enter vaild answer. [y/n]")

    else:

        areas[name] = {
            "neLng": neLng,
            "swLat": swLat,
            "neLat": neLat,
            "swLng": swLng
            }

        with open("datasets/areas.json", 'w') as f:

            json.dump(areas, f, indent=4, sort_keys=True, ensure_ascii=False)

        print(f"Added new region: {name}")



    return

def load_area(name : str = 'None'):
    """
    Load the OOH-Billboards for a specified region.
    Optionally they can be downloaded and will be stored in a JSON-file
    name : str -> Name of the region to be loaded
    """


    with open("datasets/areas.json", 'r') as f:
        areas = json.load(f)

    try:

        coords = areas[name.lower()]

        print(f"Coordinates found: {name.lower()}")
        print(coords)

    except KeyError:

        print("Area is not in database, please try a different name or enter coordinates!")

        return

    url = "https://market.crossvertise.com/api-fd/v1/media/ooh/billboards"

    params = coords


    response = requests.get(
                url,
                params=params,
                timeout = 1000
                )

    data = response.json()['data']

    print(f"{len(data)} OOH-Advertisements were found.")

    askForDownload = input("Do you want to download the information for all of them? [y/n]")


    while True:

        if askForDownload == 1 or askForDownload == 'y':

            print("Download will be started...")
            break

        elif askForDownload == 0 or askForDownload == 'n':

            print("Download aborted!")

            return

        else:

            askForDownload = input("Unexpected input! Please answer with y/n.")

            continue


    ooh_ads = {}
    for elem in data:
        ooh_ads[f'{elem['billboardId']}'] = {}
        ooh_ads[f'{elem['billboardId']}']['price'] = elem['pricePerDay']
        ooh_ads[f'{elem['billboardId']}']['contacts'] = elem['contacts']
        ooh_ads[f'{elem['billboardId']}']['name'] = elem['name']
        ooh_ads[f'{elem['billboardId']}']['notAllowed'] = elem['produktsperrkategorien']
        ooh_ads[f'{elem['billboardId']}']['type'] = elem['type']
        ooh_ads[f'{elem['billboardId']}']['lighting'] = elem['lighting']
        ooh_ads[f'{elem['billboardId']}']['location'] = elem['location']


    key_list = list(ooh_ads.keys())
    with tqdm(total = len(key_list), leave=False) as pbar:
        while len(key_list) > 0:
            try:

                for elem in key_list:

                    response = requests.get(f'{url}/{elem}', timeout = 1000)
                    response.raise_for_status()
                    x = response.json()['data']

                    avail = []
                    for i in x['availability']['decades']:

                        avail.append([i['available'], i['decadeNumber']])

                    ooh_ads[elem]['available'] = avail
                    key_list.remove(elem)
                    pbar.update(1)
            except:
                None



    print("Download successful! :)")


    today_date = dt.date.today()
    filename = f'{name}_{today_date}'
    with open(f"datasets/{filename}.json", 'w') as f:
        json.dump(ooh_ads, f, indent = 4, sort_keys = True, ensure_ascii = False)

    json_to_parquet(name, today_date)
    os.remove(f'datasets/{filename}.json')

    print(f"Data saved successfully to 'datasets/{filename}.parquet.gzip")

    return

# ---------------------------------------------------------------------------
# Master file handling
# ---------------------------------------------------------------------------
#
# Status codes in the master file (column ``booked``):
#   0 -> open: the slot is still bookable and currently free
#   1 -> booked: the slot was unavailable at the last observation
#   2 -> unsold: the booking window has closed (decade no longer offered while
#        the billboard is still listed) and the slot was free at that point
#   3 -> withdrawn: the billboard disappeared from the API while the slot was
#        still free -> final outcome unknown, exclude from training
#
# A slot that disappears while it is booked keeps status 1.

STATUS_OPEN, STATUS_BOOKED, STATUS_UNSOLD, STATUS_WITHDRAWN = 0, 1, 2, 3

MASTER_COLUMNS = [
    'id', 'decade', 'termin', 'booked', 'booked_at', 'last_checked',
    'contacts', 'lighting', 'location', 'name', 'notAllowed', 'price', 'type',
    'town',
    # additional columns
    'first_seen',        # first snapshot that contained this slot
    'price_first',       # price at first_seen
    'price_at_booking',  # last observed price while the slot was still free
    'closed_at',         # snapshot at which the slot left the offer
    'left_censored',     # booked already at first_seen -> true booking date unknown
    'n_releases',        # how often a booked slot became free again
    'id_active',         # billboard is contained in the latest snapshot
    ]


def _read_json(path):
    """Read JSON files written on Windows (cp1252) or UTF-8."""
    for enc in ('utf-8', 'cp1252'):
        try:
            with open(path, 'r', encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def _snapshot_from_json(path):
    """
    Convert a JSON snapshot (format of load_area / raw_<area>/dataDDMMYY.json)
    into the standard long format. Returns None for the old format without
    decade numbers.
    """
    raw = _read_json(path)
    rows = []
    for idx, elem in raw.items():
        avail = elem.get('available', [])
        if len(avail) == 0 or not isinstance(avail[0], (list, tuple)):
            return None
        location = elem.get('location')
        if location is None and 'postalCode' in elem:
            location = {'postalCode': elem['postalCode']}
        for is_free, dec in avail:
            rows.append({
                'id': idx,
                'decade': int(dec),
                'available': int(bool(is_free)),
                'price': elem.get('price'),
                'contacts': elem.get('contacts'),
                'lighting': elem.get('lighting'),
                'type': elem.get('type'),
                'name': elem.get('name'),
                'notAllowed': elem.get('notAllowed'),
                'location': location,
                'town': (location or {}).get('town'),
                })
    return pd.DataFrame(rows)


def load_snapshot(path):
    """
    Load one snapshot (parquet written by json_to_parquet or a JSON file) and
    return it in the standard long format with the column ``available``.
    """
    path = str(path)
    if path.endswith('.json'):
        return _snapshot_from_json(path)
    df = pd.read_parquet(path)
    df = df.copy()
    # in the parquet snapshots ``booked`` == 1 means "not available"
    df['available'] = 1 - df['booked'].astype(int)
    keep = ['id', 'decade', 'available', 'price', 'contacts', 'lighting',
            'type', 'name', 'notAllowed', 'location', 'town']
    return df[[c for c in keep if c in df.columns]]


def list_snapshots(name: str):
    """
    Find all snapshots of an area, sorted by date. Parquet files
    'datasets/<name>_<date>.parquet.gzip' (case insensitive), legacy JSON files
    'datasets/legacy/<name>_<date>.json' and raw JSON files
    'datasets/raw_<name>/dataDDMMYY.json' are considered. If several files
    exist for the same date, parquet is preferred.
    Returns a list of (date, path).
    """
    name = name.lower()
    found = {}

    raw_dir = os.path.join('datasets', f'raw_{name}')
    if os.path.isdir(raw_dir):
        for f in os.listdir(raw_dir):
            if f.startswith('data') and f.endswith('.json') and len(f) == 15:
                ddmmyy = f[4:10]
                date = f"20{ddmmyy[4:6]}-{ddmmyy[2:4]}-{ddmmyy[0:2]}"
                found[date] = os.path.join(raw_dir, f)

    legacy_dir = os.path.join('datasets', 'legacy')
    if os.path.isdir(legacy_dir):
        for f in os.listdir(legacy_dir):
            if f.lower().startswith(f'{name}_') and f.endswith('.json'):
                found[f.split('_')[1].replace('.json', '')] = os.path.join(legacy_dir, f)

    for f in os.listdir('datasets'):
        if f.lower().startswith(f'{name}_') and f.endswith('.parquet.gzip'):
            date = f.split('_')[1].replace('.parquet.gzip', '')
            if date != 'master':
                found[date] = os.path.join('datasets', f)

    return sorted(found.items())


def _apply_snapshot(master, snap, date, min_coverage=0.9, force=False):
    """
    Update the master dataframe with one snapshot (standard long format).
    master : DataFrame or None -> current master (None creates a new one)
    snap : DataFrame -> snapshot from load_snapshot
    date : str -> date of the snapshot (YYYY-MM-DD)
    """
    snap = snap.drop_duplicates(['id', 'decade']).copy()
    snap['decade'] = snap['decade'].astype(int)
    snap['available'] = snap['available'].astype(int)

    if master is None or len(master) == 0:
        master = pd.DataFrame(columns=MASTER_COLUMNS)

    if len(master) > 0:
        last = master['last_checked'].max()
        if date <= last and not force:
            print(f"Snapshot {date} is not newer than the master ({last}) -> skipped")
            return master
        active_ids = set(master.loc[master['id_active'], 'id'])
        coverage = len(active_ids & set(snap['id'])) / max(len(active_ids), 1)
        if coverage < min_coverage and not force:
            raise ValueError(
                f"Snapshot {date} only contains {coverage:.0%} of the active billboards. "
                "This looks like an incomplete download. Use force=True to apply anyway.")

    master = master.copy()
    master['decade'] = master['decade'].astype(int)
    master = master.set_index(['id', 'decade'])
    snap = snap.set_index(['id', 'decade'])

    # --- 1. new slots (new billboards or new decades) ---------------------
    new_keys = snap.index.difference(master.index)
    if len(new_keys) > 0:
        s_new = snap.loc[new_keys]
        new = pd.DataFrame(index=new_keys)
        new['termin'] = [datum(d) for d in new_keys.get_level_values('decade')]
        is_booked = s_new['available'] == 0
        new['booked'] = np.where(is_booked, STATUS_BOOKED, STATUS_OPEN)
        new['booked_at'] = np.where(is_booked, date, None)
        new['first_seen'] = date
        new['price_first'] = s_new['price'].values
        new['price_at_booking'] = np.nan
        new['closed_at'] = None
        # booked when first seen -> real booking date unknown
        new['left_censored'] = is_booked.values
        new['n_releases'] = 0
        master = pd.concat([master, new])
        print(f"{len(new_keys)} new slots ({s_new.index.get_level_values('id').nunique()} billboards)")

    # --- 2. slots contained in the snapshot -------------------------------
    keys = snap.index
    m = master.loc[keys]
    s = snap

    reopened = m['booked'].isin([STATUS_UNSOLD, STATUS_WITHDRAWN]) & (s['available'] == 1)
    newly_booked = (m['booked'].isin([STATUS_OPEN, STATUS_UNSOLD, STATUS_WITHDRAWN])
                    & (s['available'] == 0) & (m['first_seen'] != date))
    released = (m['booked'] == STATUS_BOOKED) & (s['available'] == 1)

    idx = newly_booked[newly_booked].index
    master.loc[idx, 'booked'] = STATUS_BOOKED
    master.loc[idx, 'booked_at'] = date
    # price that was valid while the slot was still free
    master.loc[idx, 'price_at_booking'] = master.loc[idx, 'price']

    idx = released[released].index
    master.loc[idx, 'booked'] = STATUS_OPEN
    master.loc[idx, 'booked_at'] = None
    master.loc[idx, 'price_at_booking'] = np.nan
    master.loc[idx, 'left_censored'] = False
    master.loc[idx, 'n_releases'] = master.loc[idx, 'n_releases'].astype(int) + 1

    idx = reopened[reopened].index
    master.loc[idx, 'booked'] = STATUS_OPEN
    master.loc[idx, 'closed_at'] = None

    # dynamic attributes and static attributes (only where present)
    master.loc[keys, 'price'] = s['price'].values
    master.loc[keys, 'contacts'] = s['contacts'].values
    master.loc[keys, 'last_checked'] = date
    master.loc[keys, 'closed_at'] = None
    for col in ['lighting', 'type', 'name', 'notAllowed', 'location', 'town']:
        if col in s.columns:
            vals = s[col]
            has = vals.notna()
            if col == 'location':
                # raw files only contain the postal code -> do not overwrite full locations
                has &= vals.apply(lambda x: isinstance(x, dict) and 'latitude' in x)
            if has.any():
                master.loc[vals[has].index, col] = vals[has].values
    # propagate static attributes to all decades of a billboard
    static = ['lighting', 'type', 'name', 'notAllowed', 'location', 'town']
    first = master.reset_index().dropna(subset=['name']).groupby('id')[static].last()
    ids = master.index.get_level_values('id')
    for col in static:
        master[col] = ids.map(first[col]) if col in first.columns else master[col]

    # --- 3. slots that are not contained in the snapshot anymore ----------
    missing = master.index.difference(keys)
    still_open = master.loc[missing, 'booked'] == STATUS_OPEN
    missing_open = still_open[still_open].index
    snap_ids = set(snap.index.get_level_values('id'))
    id_present = missing_open.get_level_values('id').isin(list(snap_ids))

    closed = missing_open[id_present]
    withdrawn = missing_open[~id_present]
    master.loc[closed, 'booked'] = STATUS_UNSOLD
    master.loc[closed, 'closed_at'] = date
    master.loc[withdrawn, 'booked'] = STATUS_WITHDRAWN
    master.loc[withdrawn, 'closed_at'] = date
    # booked slots that left the offer
    gone_booked = master.loc[missing][(master.loc[missing, 'booked'] == STATUS_BOOKED)
                                      & master.loc[missing, 'closed_at'].isna()].index
    master.loc[gone_booked, 'closed_at'] = date

    master['id_active'] = master.index.get_level_values('id').isin(list(snap_ids))

    print(f"{date}: {len(newly_booked[newly_booked])} newly booked, "
          f"{len(released[released])} released, {len(closed)} unsold (window closed), "
          f"{len(withdrawn)} withdrawn")

    master = master.reset_index()
    master['booked'] = master['booked'].astype(int)
    master['n_releases'] = master['n_releases'].fillna(0).astype(int)
    master['left_censored'] = master['left_censored'].fillna(False).astype(bool)
    master['id_active'] = master['id_active'].astype(bool)
    for col in ['price', 'price_first', 'price_at_booking', 'contacts']:
        master[col] = pd.to_numeric(master[col])
    return master[MASTER_COLUMNS].sort_values(['id', 'decade']).reset_index(drop=True)


def update_master(filename: str, force=False):
    """
    Update the master file of an area with a new snapshot.
    New billboards/decades are added, newly booked and released slots are
    marked, slots whose booking window closed become 'unsold' (2) and free
    slots of billboards that disappeared become 'withdrawn' (3).
    filename : str -> snapshot file name without extension, e.g. 'hamburg_2026-10-01'
    force : bool -> apply even if the snapshot is older or looks incomplete
    """
    name, date = filename.split('_')
    name = name.lower()
    master_path = f"datasets/{name}_master.parquet.gzip"
    master_df = pd.read_parquet(master_path)
    if 'first_seen' not in master_df.columns:
        raise ValueError("Master file has the old format. Run rebuild_master(name) once.")
    snap = load_snapshot(f"datasets/{filename}.parquet.gzip")
    master_df = _apply_snapshot(master_df, snap, date, force=force)
    master_df.to_parquet(master_path, compression='gzip')


def rebuild_master(name: str, save=True):
    """
    Rebuild the master file of an area from all available snapshots
    (see list_snapshots) in chronological order.
    name : str -> area
    save : bool -> overwrite datasets/<name>_master.parquet.gzip
    """
    master = None
    for date, path in list_snapshots(name):
        snap = load_snapshot(path)
        if snap is None:
            print(f"{path}: old format without decade numbers -> skipped")
            continue
        master = _apply_snapshot(master, snap, date, force=True)
    if save and master is not None:
        master_path = f"datasets/{name.lower()}_master.parquet.gzip"
        if os.path.exists(master_path):
            backup = master_path.replace('.parquet.gzip', '_old.parquet.gzip')
            if not os.path.exists(backup):
                os.replace(master_path, backup)
                print(f"Old master saved to {backup}")
        master.to_parquet(master_path, compression='gzip')
        print(f"Master saved to {master_path}")
    return master


# ---------------------------------------------------------------------------
# Panel dataset
# ---------------------------------------------------------------------------

def build_panel(name: str, save=True):
    """
    Panel dataset with one row per (snapshot, billboard, decade).
    Columns:
        snap, id, decade, termin, decade_days, lead_days, available, price, contacts,
        next_snap, next_available, days_to_next,
        event_booked   -> slot was free and is booked in the next snapshot
        event_released -> slot was booked and is free in the next snapshot
        final_status   -> status of the slot in the master (0-3, see above)
    Rows of the last snapshot of a slot have no next_* values.
    """
    frames = []
    for date, path in list_snapshots(name):
        snap = load_snapshot(path)
        if snap is None:
            continue
        snap = snap.drop_duplicates(['id', 'decade'])
        frames.append(pd.DataFrame({
            'snap': date,
            'id': snap['id'].values,
            'decade': snap['decade'].astype(int).values,
            'available': snap['available'].astype(int).values,
            'price': pd.to_numeric(snap['price']).values,
            'contacts': pd.to_numeric(snap['contacts']).values,
            }))
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(['id', 'decade', 'snap']).reset_index(drop=True)

    termin = {d: datum(d) for d in panel['decade'].unique()}
    panel['termin'] = panel['decade'].map(termin)
    panel['decade_days'] = decade_days(panel['decade'])
    panel['lead_days'] = (pd.to_datetime(panel['termin']) - pd.to_datetime(panel['snap'])).dt.days

    grp = panel.groupby(['id', 'decade'])
    panel['next_snap'] = grp['snap'].shift(-1)
    panel['next_available'] = grp['available'].shift(-1)
    panel['days_to_next'] = (pd.to_datetime(panel['next_snap']) - pd.to_datetime(panel['snap'])).dt.days
    panel['event_booked'] = ((panel['available'] == 1) & (panel['next_available'] == 0)).astype(int)
    panel['event_released'] = ((panel['available'] == 0) & (panel['next_available'] == 1)).astype(int)

    master = rebuild_master(name, save=save)
    panel = panel.merge(
        master[['id', 'decade', 'booked']].rename(columns={'booked': 'final_status'}),
        on=['id', 'decade'], how='left')

    if save:
        os.makedirs('datasets/prepared_data', exist_ok=True)
        out = f"datasets/prepared_data/{name.lower()}_panel.parquet.gzip"
        panel.to_parquet(out, compression='gzip')
        print(f"Panel saved to {out} ({len(panel)} rows)")
    return panel


def prepare_data(filename : str):
    """
    Data file stored in /datasets/ are loaded and prepared such that they can
    be used for further applications, i.e. Analysis, Regression, Classification
    """

    file_present = f"{filename}.npy" in os.listdir("datasets/prepared_data/")

    if file_present:

        print("There is already prepared data for this file!")
        proceed = input("Proceed anyways? [y/n]")

        if proceed == 'y':

            print("Process started!")

        else:
            return print("Process aborted.")

    print(f"Load file: '{filename}.parqet.gzip'...")


    df = pd.read_parquet(f"datasets/{filename}.parquet.gzip")

    print("Transform data...")

    # df contains a row for every decade and every id, but for every id the points have
    # to be selected only once, hence selecting only one decade
    points = gp.GeoDataFrame(
    { 'id' : [id for id in df[df['decade'] == 34].id]},
    geometry = gp.points_from_xy(
        [x['longitude'] for x in df[df['decade'] == 34].location],
        [x['latitude'] for x in df[df['decade'] == 34].location]
        ),
        crs = 'EPSG:4326'
        )
    geo_frame = gp.GeoDataFrame(df.merge(points), geometry = 'geometry', crs = 'EPSG:4326')
    geo_frame = geo_frame.to_crs(25832)

    cols = ['contacts0m', ' TKP0m', 'counts0m',
            'contacts10m', 'TKP10m', 'counts10m',
            'contacts50m', 'TKP50m', 'counts50m',
            'contacts100m', 'TKP100m', 'counts100m',
            'contacts250m', 'TKP250m', 'counts250m',
            'contacts500m', 'TKP500m', 'counts500m',
            'tkp', 'id']

    print("Search for nearby points...")

    total = []
    for index in geo_frame[geo_frame['decade'] == 34].id:
        id_list = []
        for radius in [0, 10, 50, 100, 250, 500]:
            nearby_ooh = gp.sjoin(geo_frame[geo_frame['decade'] == 34],
                geo_frame[geo_frame['decade'] == 34],
                predicate='dwithin',
                distance = radius,
                how= 'left')

            id_list.append(nearby_ooh[nearby_ooh['id_left'] == index]['contacts_right'].mean())
            id_list.append((nearby_ooh[nearby_ooh['id_left'] == index]['price_right'] / nearby_ooh[nearby_ooh['id_left'] == index]['contacts_right']).mean() * 1000)
            id_list.append(len(nearby_ooh[nearby_ooh['id_left'] == index]))
        id_list.append((nearby_ooh[nearby_ooh['id_left'] == index]['price_left'] / nearby_ooh[nearby_ooh['id_left'] == index]['contacts_left'] * 1000).mean())
        id_list.append(index)
        total.append(id_list)

    test_df = pd.DataFrame(np.array(total), columns = cols)

    fullset = df.merge(test_df)

    heads = ['id', 'termin', 'vorlauf']
    liste = []
    for i in range(len(fullset)):
        listee = []
        listee.append(fullset.iloc[i].id)
        listee.append(fullset.iloc[i].termin)
        # if (fullset.iloc[i].booked) == 1:
        #     listee.append((datetime.strptime(fullset.iloc[i]['termin'], '%Y-%m-%d') - datetime.strptime(fullset.iloc[i]['booked_at'], '%Y-%m-%d')).days)
        # else:
        listee.append((datetime.strptime(fullset.iloc[i]['termin'], '%Y-%m-%d') - datetime.strptime(fullset.iloc[i]['last_checked'], '%Y-%m-%d')).days)
        liste.append(listee)
    vorlauf = pd.DataFrame(liste, columns=heads)

    data = fullset.merge(vorlauf)

    # prices are per day, a booking covers the whole decade (10 or 11 days)
    # -> TKP per decade of the respective slot
    data['decade_days'] = decade_days(data['decade'])
    for col in [' TKP0m', 'TKP10m', 'TKP50m', 'TKP100m', 'TKP250m', 'TKP500m', 'tkp']:
        data[col] = pd.to_numeric(data[col]) * data['decade_days']

    new_df = data.drop(columns=['decade', 'termin',
                                'booked_at', 'last_checked',
                                'location', 'name',
                                'notAllowed', 'town', 'price'])

    lighting = []
    for i, elem in enumerate(new_df.lighting):
        if elem == 'B':
            lighting.append(1)
        else:
            lighting.append(0)
    typpe = []
    for i, elem in enumerate(new_df.type):
        if elem == 'GF':
            typpe.append(1)
        else:
            typpe.append(0)

    new_df['lighting'] = lighting
    new_df['type'] = typpe

    # y = []
    # x = []
    # standort_id = []
    # arr_df = test_df.to_numpy()
    # for i in range(len(geo_frame)):
    #     for j in range(len(geo_frame['available'][i])):
    #         standort_id.append(geo_frame['id'][i])
    #         y.append(np.array(geo_frame['available'][i])[j, 0])
    #         x.append([arr_df[i], np.array(geo_frame['available'][i])[j, 1]])

    # x_in = np.array([
    #     np.append(xx[0], xx[1])
    #     for xx in x
    # ])
    # y = np.array(y)


    print(f"Save to 'datasets/prepared_data/{filename}.parquet.gzip'...")

    new_df.to_parquet(f"datasets/prepared_data/{filename}.parquet.gzip")

    return print("Done! Data preparation finished.")

def json_to_parquet(name : str, date : str):
    """
    Switch json files generated from load_area to parquet file format
    name : str -> specify the area
    date : str -> specify the snapshot date
    """

    with open(f"datasets/{name}_{date}.json", 'r') as f:
        z_old = json.load(f)
    df = pd.DataFrame(z_old).T
    df.reset_index(inplace = True)
    df.rename(columns= {'index' : 'id'}, inplace = True)
    z_old = df

    cols = ['id',
        'decade',
        'termin',
        'booked',
        'booked_at',
        'last_checked',
        'contacts',
        'lighting',
        'location',
        'name',
        'notAllowed',
        'price',
        'type',
        'town']


    master_data = []
    for i, idx in enumerate(z_old['id']):
        for j, elem in enumerate(z_old.iloc[i]['available']):
            data = []
            data.append(idx)
            data.append(z_old.iloc[i]['available'][j][1])
            data.append(datum(z_old.iloc[i]['available'][j][1]))
            if z_old.iloc[i]['available'][j][0] == 1:
                data.append(0)
                data.append(np.nan)
            else:
                data.append(1)
                data.append(date)
            data.append(date)
            data.append(z_old.iloc[i]['contacts'])
            data.append(z_old.iloc[i]['lighting'])
            data.append(z_old.iloc[i]['location'])
            data.append(z_old.iloc[i]['name'])
            data.append(z_old.iloc[i]['notAllowed'])
            data.append(z_old.iloc[i]['price'])
            data.append(z_old.iloc[i]['type'])
            data.append(z_old.iloc[i]['location']['town'])
            master_data.append(data)

    new_df = pd.DataFrame(master_data, columns=cols)
    new_df.to_parquet(f"datasets/{name}_{date}.parquet.gzip", compression = 'gzip')

def all_files_to_parquet(name : str):
    """
    switch all json files for a specified area to parquet and remove the json afterwards
    name : str -> area to switch the files
    """
    files = os.listdir("datasets")
    files = [elem for elem in files if name in elem]
    files = [elem for elem in files if 'json' in elem]
    print(f"{len(files)} elements found")
    files = [elem.replace('.json', '') for elem in files]
    files = [elem.split('_') for elem in files]
    for file in files:
        name, date = file
        print(f"Change {name}_{date}...")
        json_to_parquet(name, date)
        os.remove(f'datasets/{name}_{date}.json')
    print("All files switched to parquet!")
