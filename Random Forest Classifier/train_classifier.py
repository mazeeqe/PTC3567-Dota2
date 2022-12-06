import pandas as pd
import numpy as np
from argparse import ArgumentParser
from os.path import dirname, realpath
from pickle import dump
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sys import path
from typing import Tuple, Iterable

# region to get and append the parent directory path
current = dirname(realpath(__file__))
parent = dirname(current)
path.append(parent)
# endregion

from utils.dataset import load_csv_dataset
from utils.utils import binary_classifier_metrics, binary_classifier_metrics_names


def split_dataset(data: pd.DataFrame, test_size: float = 0.3,
                  random_state: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """

    :param data:
    :param test_size:
    :param random_state:
    :return:
    """
    x = data.drop('radiant_win', axis=1).values
    y = data['radiant_win'].values

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train(x_train: np.ndarray, y_train: np.ndarray, columns: Iterable[str], number_trees: int,
          max_tree_depth: int = None, random_state: int = None, save_name: str = None) -> RandomForestClassifier:
    clf = RandomForestClassifier(n_estimators=number_trees, max_depth=max_tree_depth, random_state=random_state)
    clf.fit(x_train, y_train)

    if save_name is not None:
        with open(save_name, 'wb') as file:
            dump((columns, clf), file)

    return clf


def measure_metrics(classifier, x_test, y_test, metrics_to_use: Iterable[str] = ('confusion matrix', 'accuracy')):
    y_pred = classifier.predict(x_test)

    metrics = binary_classifier_metrics(*confusion_matrix(y_test, y_pred).ravel())
    for metric in metrics_to_use:
        print(metrics[metric])


def main(csv_data_path: str = parent,
         csv_data_name: str = 'Dota2MatchesData.csv',
         test_size: float = 0.3,
         random_state: int = None,
         number_of_trees: int = 100,
         max_tree_depth: int = None,
         save_model_name: str = None,
         metrics: Iterable[str] = ('confusion matrix', 'accuracy'),
         drop_columns: Iterable[str] = ('duration', 'start_time', 'region', 'radiant_gold_adv', 'radiant_xp_adv',
                                        'dire_score', 'radiant_score')) -> None:
    """

    :param csv_data_path:
    :param csv_data_name:
    :param test_size:
    :param random_state:
    :param number_of_trees:
    :param max_tree_depth:
    :param save_model_name:
    :param metrics:
    :param drop_columns:
    """
    df = load_csv_dataset(csv_data_path, csv_data_name, drop_columns)
    x_train, x_test, y_train, y_test = split_dataset(df, test_size, random_state)
    clf = train(x_train, y_train, df.columns.values.tolist(), number_of_trees, max_tree_depth,
                random_state, save_model_name)
    measure_metrics(clf, x_test, y_test, metrics)


if __name__ == '__main__':
    parser = ArgumentParser(prog='Random Forest Classifier for DOTA 2 ')
    parser.add_argument('--csv_data_path', type=str, default=parent)
    parser.add_argument('--csv_data_name', type=str, default='Dota2MatchesData.csv')
    parser.add_argument('--test_size', type=float, default=0.3)
    parser.add_argument('--random_state', type=int)
    parser.add_argument('--number_of_trees', type=int, default=100)
    parser.add_argument('--max_tree_depth', type=int)
    parser.add_argument('--save_model_name', type=str)
    parser.add_argument('--metrics', type=str, nargs='*', choices=binary_classifier_metrics_names,
                        default=['confusion matrix', 'accuracy'])
    parser.add_argument('--drop_columns', type=str, nargs='*',
                        default=('duration', 'start_time', 'region', 'radiant_gold_adv', 'radiant_xp_adv',
                                 'dire_score', 'radiant_score'))
    args = parser.parse_args()

    main(**vars(args))
