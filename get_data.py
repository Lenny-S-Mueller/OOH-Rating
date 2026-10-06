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

def update_master(filename: str):
    """
    Compare downloaded file for a specific area with the masterfile, that contains
    all the information. New OOH-ads can be added, ads now booked are marked as
    such and expired ads are also noted
    filename : str -> file with new contents to be compared 
    """
    name, date = filename.split('_')


    master_df = pd.read_parquet(f"datasets/{name}_master.parquet.gzip")
    new_df = pd.read_parquet(f"datasets/{filename}.parquet.gzip")

    expired_ads = len(master_df.loc[
            (master_df["termin"] < date) & (master_df['booked'] == 0),
            "booked"
        ])
    print(f"{expired_ads} ads expired")

    master_df.loc[
        (master_df["termin"] < date) & (master_df['booked'] == 0),
        "booked"
    ] = 2

    mask = find_mask(master_df, new_df)

    print(f"{len(mask[mask == True])} newly booked places")

    master_df.loc[mask, 'booked'] = 1
    master_df.loc[mask, 'booked_at'] = date

    master_ids = set(master_df["id"])
    new_ids = set(new_df["id"])

    sold_out_ids = master_ids - new_ids


    mask = (
        master_df["id"].isin(sold_out_ids) &
        (master_df["booked"] == 0)
    )

    print(f"{len(mask[mask == True])} additional bookings!")

    master_df.loc[mask, 'booked'] = 1
    master_df.loc[mask, 'booked_at'] = date
    master_df.last_checked = date


    master_df.to_parquet(f"datasets/{name}_master.parquet.gzip", compression='gzip')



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
