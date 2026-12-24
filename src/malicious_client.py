import torch

def generate_malicious_update(client_model_state_dict, local_dataset, device):
    # ===  IMPLEMENT  SIMULATED ATTACK BELOW ===
    malicious_state_dict = {}
    for key, param in client_model_state_dict.items():
        # Example: adding large Gaussian noise
        malicious_state_dict[key] = param + torch.randn_like(param) * 10.0
        
    return malicious_state_dict