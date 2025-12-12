from SpT.process_data import *
import numpy as np
import pandas as pd
import random

a=read_data()
print(a.head())
print(f"数据总行数: {len(a)}")
print(f"数据总列数: {len(a.columns)}")
print(a.columns)