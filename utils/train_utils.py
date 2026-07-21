import pandas as pd
import torch
from typing import Literal
from torch.utils.data import Dataset

class StaticGraphDataset(Dataset):
    def __init__(self,df:pd.DataFrame):
        self.src=torch.tensor(df["u"].values,dtype=torch.long)
        self.dst=torch.tensor(df["i"].values,dtype=torch.long)

    def __len__(self):
        return len(self.src)

    def __getitem__(self,idx):
        return self.src[idx],self.dst[idx]

class TrainUtils:
    @staticmethod
    def split_graph_df(
            df:pd.DataFrame,
            train_ratio:float=0.7,
            val_ratio:float=0.1,
            random_state:int=42
        ):
        """
        Input:
            df
            train_ratio
            val_ratio
            random_state
        Return:
            train_df
            val_df
            test_df
        """
        
        # 전체 행을 무작위로 섞고 인덱스 초기화
        df=df.sample(
            frac=1,
            random_state=random_state,
        ).reset_index(drop=True)
        n=len(df)
        train_end=int(n*train_ratio)
        val_end=int(n*(train_ratio+val_ratio))
        train_df=df.iloc[:train_end].reset_index(drop=True)
        val_df=df.iloc[train_end:val_end].reset_index(drop=True)
        test_df=df.iloc[val_end:].reset_index(drop=True)
        return train_df,val_df,test_df

    @staticmethod
    def get_edge_label(
            pos_edge_size:int,
            neg_edge_size:int,
            device:torch.device
        ):
        """
        """
        pos_label=torch.ones(
            (pos_edge_size,1),
            device=device,
            dtype=torch.float32,
        ) # [B,1]
        neg_label=torch.zeros(
            (neg_edge_size,1),
            device=device,
            dtype=torch.float32,
        ) # [B,1]
        edge_label=torch.cat([pos_label,neg_label],dim=0) # [2B,1]
        return edge_label