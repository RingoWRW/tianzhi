import torch
import numpy as np
from typing import Optional


if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'

def pairs_from_score_matrix(scores: torch.Tensor,
                            invalid: np.array,
                            num_select: int,
                            min_score: Optional[float] = None,
                           ):
    assert scores.shape == invalid.shape
    if isinstance(scores, np.ndarray):
        scores = torch.from_numpy(scores)
    invalid = torch.from_numpy(invalid).to(scores.device)
    if min_score is not None:
        invalid |= scores <= min_score
    # scores.masked_fill_(invalid, float('-inf'))
    scores.masked_fill_(invalid, float(torch.tensor(0)))

    topk = torch.topk(scores, num_select, dim=1)
    indices = topk.indices.cpu().numpy()
    valid = topk.values.isfinite().cpu().numpy()

    pairs = []
    scores = scores.cpu().numpy()
    for i, j in zip(*np.where(valid)):
        pairs.append((i, indices[i, j], scores[i, indices[i,j]]))
    return pairs


def retrieval_result(db_feature, db_feature_name, query_feature, query_feature_name, topk, alltopk, output, old_pair):


    db_names_h5 = list(db_feature_name.keys())
    query_names_h5 = list(query_feature_name.keys())
    all_pairs = []

    query_feature_tensor = torch.tensor(query_feature)
    sim = torch.einsum('id,jd->ij', query_feature_tensor.to(device), torch.tensor(db_feature).to(device))
    self = np.array(query_names_h5)[:, None] == np.array(db_names_h5)[None]
    pairs = pairs_from_score_matrix(sim, self, topk, min_score=0, )
    all_pairs.extend(pairs)

    new_pairs = []
    # sorted_data = sorted(all_pairs, key=lambda x: (x[0], -x[2]))
    # lenth_query = len(query_names_h5)

    for ii in range(0, len(all_pairs), 12*topk):
        sorted_data = sorted(all_pairs[ii:ii+12*topk], key=lambda x: x[2], reverse=True)
        for k in range(alltopk):
                query_name = query_names_h5[sorted_data[k][0]]
                db_name = db_names_h5[sorted_data[k][1]]
                one_score = sorted_data[k][2]
                new_pairs.append((query_name, db_name, one_score))
    
    # new version
    # for i in range(len(sorted_data)):
    #     query_name = query_names_h5[sorted_data[i][0]]
    #     db_name = db_names_h5[sorted_data[i][1]]
    #     one_score = sorted_data[i][2]
    #     new_pairs.append((query_name, db_name, one_score))
    
    if old_pair == None:
        pass
    else:
        combine_list = []
        new_list = []
        for j in range(0, len(new_pairs), alltopk):
           combine_list = old_pair[j:j+alltopk] + new_pairs[j:j+alltopk]
           combine_list = sorted(combine_list, key=lambda x: x[2], reverse=True)
           new_list.extend(combine_list[:alltopk])
           combine_list = []
        new_pairs = new_list
      
    return new_pairs
