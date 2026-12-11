import pandas as pd
import os
import json
import yaml
import jsonlines
from typing import List, Dict, Any


##############################################################
# MARK: Json file handling functions 
##############################################################
def load_json(file_path: str) -> Dict[str, Any]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with open(file_path, 'r') as f:
        data = json.load(f)

    return data

def save_json(file_path: str, data: Dict[str, Any]) -> None:
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))

    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)


##############################################################
# MARK: JSONL file handling functions
##############################################################
def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with jsonlines.open(file_path, 'r') as reader:
        data = [obj for obj in reader]

    return data

def save_jsonl(file_path: str, data: List[Dict[str, Any]]) -> None:
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))

    with jsonlines.open(file_path, 'w') as writer:
        for obj in data:
            writer.write(obj)

def write_jsonl(file_path: str, data: Dict[str, Any]) -> None:
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))

    with jsonlines.open(file_path, 'a') as writer:
        writer.write(data)

def read_jsonl(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with jsonlines.open(file_path, 'r') as reader:
        data = [obj for obj in reader]

    df = pd.DataFrame(data)
    return df

##############################################################
# MARK: YAML file handling functions
##############################################################
def load_yaml(file_path: str) -> Dict[str, Any]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)

    return data

def save_yaml(file_path: str, data: Dict[str, Any]) -> None:
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))

    with open(file_path, 'w') as f:
        yaml.dump(data, f)
