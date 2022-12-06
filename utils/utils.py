from typing import Dict

import pandas as pd
from requests import get


def get_heroes_name(url: str = "https://api.opendota.com/api/heroes") -> Dict[int, str]:
    """
    Get hero name and id from url
    :param url: address for the heroes json
    :return: dictionary with hero id as keys and hero name as values
    """
    data = get(url)
    df = pd.DataFrame(data=data.json())
    return {row['id']: row['localized_name'] for _, row in df.iterrows()}


heroes_names = get_heroes_name()
