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


def retrieval_result(db_feature, db_feature_name, query_feature, query_feature_name, topk, output, old_pair):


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
    sorted_data = sorted(all_pairs, key=lambda x: x[2], reverse=True)
    lenth_query = len(query_names_h5)

    # old version
    for ii in range(lenth_query):
        query_name = query_names_h5[ii]
        for k in range(topk):
            if ii + k <= len(sorted_data):
                db_name = db_names_h5[sorted_data[ii  + k][1]]
                one_score = sorted_data[ii + k][2]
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
        # for i in range(len(new_pairs)):
        #     if new_pairs[i][2] <= old_pair[i][2]:
        #         new_pairs[i] = old_pair[i]
        new_pairs_np = np.array(new_pairs, dtype=object)  # shape: (n, 3)
        old_pair_np = np.array(old_pair, dtype=object)
        new_pairs_scores = new_pairs_np[:, 2].astype(float)
        old_pair_scores = old_pair_np[:, 2].astype(float)

        # 比较 scores, 找到符合条件的索引
        condition = new_pairs_scores <= old_pair_scores
        new_pairs_np[condition] = old_pair_np[condition]
        new_pairs = new_pairs_np.tolist()
    
    # with open(output, "w") as f:
        # f.write("\n".join(" ".join([i, j]) for i, j, _ in new_pairs))

    return new_pairs
