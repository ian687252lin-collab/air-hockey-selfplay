"""每個測試開始前固定亂數：同一份程式跑幾次結果都一樣，不會偶爾沒過。"""
import pytest
import torch


@pytest.fixture(autouse=True)
def fixed_random_numbers():
    torch.manual_seed(0)
