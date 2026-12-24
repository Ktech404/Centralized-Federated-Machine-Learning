import torch

# --- TEST: calculate client anomaly scores using distance from the coordinate-wise median update.
def detect_malicious_clients(global_state_dict,client_state_dicts,k=3.5): #Slightly increasing the threshold here to prevent false positives
    client_updates=[]
    for client_state in client_state_dicts:
        update=[]
        for key,param in global_state_dict.items():
            if torch.is_floating_point(param):
                update.append((client_state[key]-param).flatten())
        client_updates.append(torch.cat(update))

    updates=torch.stack(client_updates)
    median_update=torch.median(updates,dim=0).values
    scores=torch.linalg.vector_norm(updates-median_update,dim=1)

    median_score=torch.median(scores)
    mad=torch.median(torch.abs(scores-median_score))
    threshold=median_score+k*1.4826*mad

    flagged_clients=torch.where(scores>threshold)[0].tolist()

    return flagged_clients,scores.tolist(),threshold.item()
