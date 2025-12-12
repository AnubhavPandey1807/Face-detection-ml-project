from facenet_pytorch import InceptionResnetV1
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# pretrained model (vggface2) - returns 512-d embeddings
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)