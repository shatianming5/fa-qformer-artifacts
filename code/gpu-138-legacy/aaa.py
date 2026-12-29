import torch
print(torch.cuda.device_count())
print(torch.cuda.set_device("cuda:0"))