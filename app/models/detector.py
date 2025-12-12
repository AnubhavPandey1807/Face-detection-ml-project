from facenet_pytorch import MTCNN
import torch


# pick device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# keep_all=True to detect multiple faces, margin handled later
mtcnn = MTCNN(keep_all=True, device=device)