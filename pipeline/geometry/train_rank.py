"""Shared candidate ranker; manual labels enter only the training and validation partitions."""
from pathlib import Path
import json,time,argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class Rank(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.per=nn.Sequential(nn.Linear(n,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,80),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(240,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x,m):
        h=self.per(x)
        mean=(h*m[:,:,None]).sum(1,keepdim=True)/m.sum(1)[:,None,None].clamp_min(1)
        maxv=h.masked_fill(~m[:,:,None],-1e4).amax(1,keepdim=True)
        return self.head(torch.cat([h,maxv.expand_as(h),mean.expand_as(h)],2)).squeeze(-1).masked_fill(~m,-1e4)
