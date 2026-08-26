"""
Relevant functions for loading the preprocessed data,
setting up the relevant model, training the model and 
evaluate the results.
"""
import os
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
    )
import matplotlib.pyplot as plt
import joblib
from get_data import prepare_data


def _load_data(data):
    """
    Simple rearrangement of the input
    """
    x_data = data[:, :25].astype(float)
    y_data = data[:, 25].astype(int)
    standort_id = data[:, 26]

    return x_data, y_data, standort_id

def _print_confusion_matrix(y_true, y_pred):
    """
    Confusion-Matrix for a set of labels and predictions of two classes
    """
    confusion_mat = confusion_matrix(y_true, y_pred)

    print(f"Confusion Matrix:\n"
          f"              Pred 0   Pred 1\n"
          f"Actual 0      {confusion_mat[0,0]:6d}  {confusion_mat[0,1]:6d}\n"
          f"Actual 1      {confusion_mat[1,0]:6d}  {confusion_mat[1,1]:6d}")

def _plot_pr_curve(y_true, predicted_prob, filename):
    """
    Plot of the Precision-Recall-Curve for a set of labels and 
    predicted probabilities of two classes
    """
    plt.style.use("plot_layout.mplstyle")
    fig, ax = plt.subplots(1, 2, layout = 'constrained', figsize = (12, 5))

    precision, recall, thresholds = precision_recall_curve(y_true, predicted_prob)
    ap_score = average_precision_score(y_true, predicted_prob)
    del thresholds

    ax[0].plot(recall, precision, color= 'blue', linewidth = 2)
    ax[0].set_xlim(-0.05, 1.05)
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].set_title(f"Target: booked, AUC = {ap_score:.3f}")
    ax[0].grid()

    precision, recall, thresholds = precision_recall_curve(1 - y_true, 1 - predicted_prob)
    ap_score = average_precision_score(1 - y_true, 1 - predicted_prob)
    del thresholds

    ax[1].plot(recall, precision, color= 'red', linewidth = 2)
    ax[1].set_xlim(-0.05, 1.05)
    ax[1].set_ylim(-0.05, 1.05)
    ax[1].set_title(f"Target: free, AUC = {ap_score:.3f}")
    ax[1].grid()

    fig.suptitle(f"Precision-Recall-Curve for {filename}")
    fig.supxlabel("Recall")
    fig.supylabel("Precision")
    plt.savefig(f"models/plots/{filename}_pr_curve.pdf")
    print(f"PR-Curve plotted to /models/plots/{filename}_pr_curve.pdf")

def _plot_bars(filename, r2, roc, pr, base):
    """
    Bar plot of different metrics compared to baseline
    """
    plt.style.use("plot_layout.mplstyle")
    fig, ax = plt.subplots(layout = 'constrained')
    ax.grid()

    x_values = np.array([0, 1, 2.5, 3.5, 5, 6])
    x_labels = ['R2-Score', 'ROC-AUC', 'PR-AUC']

    heights = np.array([r2.mean(), base, roc.mean(), 0.5, pr.mean(), 1 - base])
    errors = np.array([r2.std(), np.nan, roc.std(), np.nan, pr.std(), np.nan])
    colors = np.array(['tab:blue', 'black', 'tab:orange', 'black', 'tab:green', 'black'])
    ax.bar(x_values, heights, width = 0.5, color = colors)
    ax.set_xticks([0.5, 3, 5.5])
    ax.set_xticklabels(x_labels)
    ax.errorbar(x_values, heights, yerr = errors,
                fmt = '', linestyle = '', elinewidth = 1, ecolor = 'black')
    ax.set_ylabel(r"Score [mean $\pm$ std.]")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{filename} (based on 10 sims)")
    fig.savefig(f"models/plots/{filename}_bar_plots.pdf")

def init_model(model_type : str = 'classifier', loadfile : str = 'None'):
    """
    Setting up the RandomForset either from scratch or with defined
    parameters from loadfile
    type: str -> What RandomForest should be used (classifier or regressor)
    loadfile : str -> From where an already existing forest should be loaded
    """
    if loadfile != 'None':
        try:
            model = joblib.load(f"models/{loadfile}")
            return model
        except NameError:
            print(f"File '{loadfile}' not found!")
            return None
    else:
        if model_type == 'classifier':
            model = RandomForestClassifier()
            return model
        elif model_type == 'regressor':
            model = RandomForestRegressor()
            return model
        else:
            print("Invalid model type. Choose between classifier or regressor.")
            return None

def area_analysis(area : str, model_type : str = 'classifier'):
    """
    Full analysis of a specified area including, description of the dataset, 
    training a classificator on the dataset and testing.
    model_type : str -> classifier or regressor
    area : str -> Specify area to analyze from 'datasets'
    """

    model = init_model(model_type=model_type)

    if f"{area}.npy" in os.listdir("datasets/prepared_data"):
        data = np.load(f"datasets/prepared_data/{area}.npy")
    elif f"{area}.json" in os.listdir("datasets"):
        print("Preprocessed data not found! But raw data was found")
        preprocess = input("Do you want to prepare this data and then proceed? [y/n]")

        if preprocess == 'y':
            name, date = area.split('_')
            prepare_data(name = name, date = date)
            data = np.load(f"datasets/prepared_data/{area}.npy")

        else:
            return
    else:
        print("Analysis stopped!")
        return

    x_data, y_data, standort_id = _load_data(data)

    x_train, x_test, y_train, y_test = train_test_split(x_data, y_data,
                                                        test_size=0.2, random_state=42)

    print(f"\033[95m{area}\033[0m: {len(np.unique(standort_id))} places")
    print(f"{len(standort_id)} samples")
    print(f"Booking rate: {(1 - y_data.mean()) * 100 :.2f}%")
    print("")

    #Mixed split

    # model.fit(x_train, y_train)
    # print(f"\033[92mMixed splits\033[0m: ({len(y_train)} train / {len(y_test)} test)")
    # print(f"Training score = {model.score(x_train, y_train) :.3f}")
    # print(f"Testing score = {model.score(x_test, y_test) :.3f}")
    # _print_confusion_matrix(y_test, model.predict(x_test))
    # print("")
    score_list = np.empty(10)
    roc_list = np.empty(10)
    pr_list = np.empty(10)

    for i in range(10):
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=i
            )

        train_idx, test_idx = next(
            gss.split(x_data, y_data, groups=standort_id)
            )

        x_train, x_test = x_data[train_idx], x_data[test_idx]

        y_train, y_test = y_data[train_idx], y_data[test_idx]

        model.fit(x_train, y_train)

        roc_auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
        pr_auc = average_precision_score(
                (y_test == 0).astype(int),
                model.predict_proba(x_test)[:, 0]
                )
        score_list[i] = model.score(x_test, y_test)
        roc_list[i] = roc_auc
        pr_list[i] = pr_auc

    print(f"\033[92mGroupShuffle-Splits example\033[0m: ({len(y_train)} train / {len(y_test)} test)")
    print(f"Training score = {model.score(x_train, y_train) :.3f}")
    print(f"Testing score = {model.score(x_test, y_test) :.3f}")
    _print_confusion_matrix(y_test, model.predict(x_test))
    print("")

    roc_auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    pr_auc = average_precision_score(
            (y_test == 0).astype(int),
            model.predict_proba(x_test)[:, 0]
            )
    print(f"\033[94mROC-AUC\033[0m: {roc_auc:.3f}, \033[94mPR-AUC\033[0m: {pr_auc:.3f}")
    _plot_pr_curve((y_test== 0).astype(int), model.predict_proba(x_test)[:, 0], area)
    _plot_bars(area, score_list, roc_list, pr_list, (y_test == 1).mean())
    print("")

    feature_imp = model.feature_importances_
    print("\033[92mFeature importance:\033[0m")
    cols = ['price', 'contacts', ' TKP', 'counts',
                'price10m', 'contacts10m', 'TKP10m', 'counts10m',
                'price50m', 'contacts50m', 'TKP50m', 'counts50m',
                'price100m', 'contacts100m', 'TKP100m', 'counts100m',
                'price250m', 'contacts250m', 'TKP250m', 'counts250m',
                'price500m', 'contacts500m', 'TKP500m', 'counts500m', 'vorlauf']

    important_features = sorted(zip(feature_imp, cols), reverse=True)
    for wert, label in important_features:
        print(f"{label} : {wert:.3f}")
    print("")


    print("Dumping model...")
    joblib.dump(model, f"models/model_{area}.pkl")
    print(f"Model saved to 'models/model_{area}.pkl'")

def feature_analysis(area : str):
    """
    Train model for a specified area by only using subsets of the features
    to identify how much important singular features may be
    area : str -> Specify area to analyze from 'datasets
    """
    model = init_model(model_type='classifier')

    if f"{area}.npy" in os.listdir("datasets/prepared_data"):
        data = np.load(f"datasets/prepared_data/{area}.npy")
    elif f"{area}.json" in os.listdir("datasets"):
        print("Preprocessed data not found! But raw data was found")
        preprocess = input("Do you want to prepare this data and then proceed? [y/n]")

        if preprocess == 'y':
            name, date = area.split('_')
            prepare_data(name = name, date = date)
            data = np.load(f"datasets/prepared_data/{area}.npy")

        else:
            return
    else:
        print("Analysis stopped!")
        return

    x_data, y_data, standort_id = _load_data(data)

    gss = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=42
                )

    train_idx, test_idx = next(
        gss.split(x_data, y_data, groups=standort_id)
        )

    for i in range(25):
        x_train, x_test = x_data[train_idx, :i+1], x_data[test_idx, :i+1]

        y_train, y_test = y_data[train_idx], y_data[test_idx]

        model.fit(x_train, y_train)
        r2score = model.score(x_test, y_test)
        roc_auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
        pr_auc = average_precision_score(
                    (y_test == 0).astype(int),
                    model.predict_proba(x_test)[:, 0]
                    )

        print(f"Features: {i+1}")
        print(f"R2-Score: {r2score :3f}    ROC-AUC: {roc_auc :3f}   PR-AUC: {pr_auc :.3f}")
        print("")
