import sys
from dataset import get_IoTIDS, get_Iomt, get_Iomt_flow, get_cicids, get_ciciot, get_unsw_nb15, get_ciciomt, get_N_biot ,get_edge_IIoTset
from models import  CicIDS, CicIoT, CicIoMT, IoTIDSModel, IomtModel, IomtModelFlow, N_biot ,UnswModel, EdgeIIoTModel 

def get_dataset_and_model(cfg):
    dataset_name = cfg.dataset
    if dataset_name == "ciciot":
        model = CicIoT()
        trainset, testset, valset = get_ciciot()
    elif dataset_name =="ciciomt":
        model = CicIoMT()
        trainset, testset, valset = get_ciciomt()
    elif dataset_name =="nabiot":
        model = N_biot()
        trainset, testset, valset = get_N_biot()
    elif dataset_name =="unsw":
        model = UnswModel()
        trainset, testset, valset = get_unsw_nb15()
    elif dataset_name =="cicids":
        model = CicIDS()
        trainset, testset, valset = get_cicids()
    elif dataset_name =="edgeiiot":
        model = EdgeIIoTModel()
        trainset, testset, valset = get_edge_IIoTset()
    elif dataset_name =="iotids":
        model = IoTIDSModel()
        trainset, testset, valset = get_IoTIDS()
    elif dataset_name =="iomt_flow":
        model = IomtModelFlow()
        trainset, testset, valset = get_Iomt_flow()

    return model, trainset, testset, valset




class DualOutput:
    def __init__(self, file):
        self.terminal = sys.stdout
        self.log = open(file, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


        