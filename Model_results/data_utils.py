import pandas as pd
import torch
import os
from typing import List, Optional, Tuple
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

class Data_utils(object):
    def __init__(self) -> None:
        """Initialize data_utils class given the arguments from inference_main.py parse_args() function
        """

        self.train_data: Optional[List[torch.Tensor]] = None
        self.val_data: Optional[List[torch.Tensor]] = None
        self.test_data: Optional[List[torch.Tensor]] = None

        self.cur_data: Optional[List[torch.Tensor]] = None

        self.train_dataloader: Optional[DataLoader] = None
        self.val_dataloader: Optional[DataLoader] = None
        self.test_dataloader: Optional[DataLoader] = None

        self.cur_dataloader: Optional[DataLoader] = None

    def split_data(self) -> pd.DataFrame:
        data = pd.read_csv("Data/water_potability.csv", index_col=None)
        # Split data depending on hardness in reference and current data
        data_reference = data.loc[(data['Hardness'] <= 186) ]
        data_current = data.loc[(data['Hardness'] > 186)]
        data_reference.to_csv('Data/dataset_reference.csv', sep=',', encoding='utf-8')
        data_current.to_csv('Data/dataset_current.csv', sep=',', encoding='utf-8')
        return data_reference


    def data_cleaning(self, dataset: pd.DataFrame) -> pd.DataFrame:
        # replace NaN data with mean of the column
        mean = dataset.mean()
        dataset.fillna(mean,inplace=True)

        # use min-max normalization
        for column in dataset.columns: 
            dataset[column] = (dataset[column] - dataset[column].min()) / (dataset[column].max() - dataset[column].min())
        
        return dataset


    def pandas_to_tensor(self, dataset: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        df_values = dataset.drop(columns=['Potability'])
        df_labels = dataset['Potability']

        tensor_values = torch.tensor(df_values.to_numpy(), dtype=torch.float32) 
        tensor_labels = torch.tensor(df_labels.to_numpy(), dtype=torch.float32)   

        return tensor_values, tensor_labels

    def create_dataloader(self, data: torch.Tensor, labels: torch.Tensor, batch_size: int) -> DataLoader:
        dataset = TensorDataset(data, labels)
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return data_loader

    def load_train_data(self, batch_size: int) -> None:
        existing_data = os.listdir("Data/")
        if "dataset_reference_.csv" in existing_data:
            data_reference = pd.read_csv("Data/dataset_reference.csv", index_col=None)
        else:
            data_reference = self.split_data()

        # replace NaN data with mean of the column
        data_reference = self.data_cleaning(data_reference)    

        train_set, rest_set = train_test_split(data_reference, test_size=0.2)
        val_set, test_set = train_test_split(rest_set, test_size=0.5)

        train_values, train_labels = self.pandas_to_tensor(train_set)
        val_values, val_labels = self.pandas_to_tensor(val_set)
        test_values, test_labels = self.pandas_to_tensor(test_set)

        self.train_dataloader = self.create_dataloader(train_values, train_labels, batch_size)
        self.val_dataloader = self.create_dataloader(val_values, val_labels, batch_size)
        self.test_dataloader = self.create_dataloader(test_values, test_labels, batch_size)

        self.train_data = [train_values, train_labels]
        self.val_data = [val_values, val_labels]
        self.test_data = [test_values, test_labels]

    def load_test_data(self, batch_size: int) -> None:

        data_current = pd.read_csv("Data/dataset_current.csv", index_col=None)

        data_current = self.data_cleaning(data_current)

        cur_values, cur_labels = self.pandas_to_tensor(data_current)

        self.cur_dataloader = self.create_dataloader(cur_values, cur_labels, batch_size)

        self.cur_data = [cur_values, cur_labels]
