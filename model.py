"""
Federated Averaging (FedAvg) from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_mlp_classifier
import torch
import torch.nn as nn

class _MLPClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
    
        return x


def build_mlp_classifier(input_size, hidden_size, num_classes):
    # TODO: return an nn.Module mapping (N, input_size) floats to (N, num_classes) logits
    model = _MLPClassifier(input_size, hidden_size, num_classes)
    # print (model.state_dict().keys())
    return model

# Step 2 - build_synthetic_dataset
def build_synthetic_dataset(num_samples, input_size, num_classes, seed):
    # TODO: build a seeded synthetic dataset of (features, labels) tensors
    torch.manual_seed(seed)

    features = torch.rand(num_samples, input_size)

    # Generate 1000 binary labels (0 or 1)
    labels = torch.randint(0, 2, (num_samples,))
    return features, labels

# Step 3 - train_test_split_dataset
import torch
from torch.utils.data import TensorDataset, random_split, DataLoader

def train_test_split_dataset(features, labels, test_fraction, seed):
    # TODO: seeded shuffle of row indices, then slice into train and test sets
    dataset = TensorDataset(features, labels)
    
    test_size = int(test_fraction * len(dataset))
    train_size = len(dataset) - test_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size], generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)

    tr_all_features, tr_all_labels = next(iter(train_loader))
    te_all_features, te_all_labels = next(iter(test_loader))

    return tr_all_features, tr_all_labels, te_all_features, te_all_labels

# Step 4 - partition_data_iid
import torch
import numpy as np
def partition_data_iid(train_features, train_labels, num_clients, seed):
    # TODO: Shuffle the M rows with seed and split them evenly across num_clients clients.
    torch.manual_seed(seed)
    n = len(train_features)
    indices = np.arange(n)        
    
    if num_clients > 0:
        bucket_size = n//num_clients
        extra = n%num_clients
    else:
        np.random.shuffle(indices)
        return [[train_features[indices], train_labels[indices]]]

    fold_size = [bucket_size + (1 if i < extra else 0) for i in range(num_clients)]
    # print (fold_size)

    lst = []
    start = 0
    for i in range(num_clients):
        lst.append([train_features[start:start+fold_size[i]],  train_labels[start:start+fold_size[i]]])
        start += fold_size[i]

    # 4. Extract feature and label groups using the indices
    # feature_groups = [ for idx in grouped_indices]
    # label_groups = [ for idx in grouped_indices]

    return lst

# Step 5 - partition_data_non_iid
import torch
def partition_data_non_iid(train_features, train_labels, num_clients, shards_per_client, seed):
    # TODO: Sort the data by label and assign label-contiguous shards to each client.
    
    num_samples = len(train_labels)
    total_shards = num_clients * shards_per_client
    shard_size = num_samples // total_shards
    
    if shard_size == 0:
        raise ValueError("The total number of shards requested exceeds the dataset size.")
        
    # Step 1: Sort features and labels by label values
    sorted_indices = np.argsort(train_labels)
    sorted_features = train_features[sorted_indices]
    sorted_labels = train_labels[sorted_indices]
    
    # Step 2: Set up an array representing all available shard IDs
    shard_indices = np.arange(total_shards)
    np.random.shuffle(shard_indices)  # Shuffle shard assignment mapping
    
    # Split the shard IDs equally among the number of clients
    # Each client gets an array of shape (shards_per_client,)
    client_shard_mapping = np.split(shard_indices, num_clients)
    
    # Step 3: Distribute data slices based on assigned shard IDs
    client_data = {}
    res = []
    
    for client_id in range(num_clients):
        assigned_shards = client_shard_mapping[client_id]
        
        client_features_list = []
        client_labels_list = []
        
        for shard_id in assigned_shards:
            start_idx = shard_id * shard_size
            end_idx = (shard_id + 1) * shard_size
            
            client_features_list.append(sorted_features[start_idx:end_idx])
            client_labels_list.append(sorted_labels[start_idx:end_idx])

        # 1. Flatten the list of shards into a continuous NumPy array
        np_features = np.concatenate(client_features_list, axis=0)
        np_labels = np.concatenate(client_labels_list, axis=0)
        
        # 2. Convert directly to PyTorch Tensors
        # torch.from_numpy shares memory safely with the processed arrays
        torch_features = torch.from_numpy(np_features).float()
        torch_labels = torch.from_numpy(np_labels).long()
        
        # 3. Append the tensors as a list/tuple pairing
        res.append([torch_features, torch_labels])
    return res

# Step 6 - count_client_samples
def count_client_samples(client_partitions):
    # TODO: return a list of per-client sample counts in the same order
    return [len(client_partition[1]) for client_partition in client_partitions]

# Step 7 - iterate_client_batches
def iterate_client_batches(client_features, client_labels, batch_size, seed):
    # TODO: shuffle one client's data with the seed and slice it into batches of size B
    n = client_labels.shape[0]

    res = []
    i = 0
    while i < n:
        feats = client_features[i:i+batch_size]
        labels = client_labels[i:i+batch_size]
        res.append([feats, labels])
        i += batch_size    

    return res

# Step 8 - compute_batch_loss
def compute_batch_loss(model, batch_features, batch_labels):
    # TODO: Compute the cross-entropy loss for one batch given the model
    logits = model(batch_features)
    return torch.nn.functional.cross_entropy(logits, batch_labels)

# Step 9 - local_sgd_step
def local_sgd_step(model, optimizer, batch_features, batch_labels):
    # TODO: perform one SGD update (forward, loss, backward, step) and return the float loss
    optimizer.zero_grad()
    loss = compute_batch_loss(model, batch_features, batch_labels)
    loss.backward()
    optimizer.step()
    
    # print (loss.item())
    return loss.item()

# Step 10 - train_client_local
def train_client_local(model, client_features, client_labels, local_epochs, batch_size, learning_rate, seed):
    # TODO: train one client for local_epochs of SGD and return its state dict
    import collections
    optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)

    # state = collections.OrderedDict()

    batches = iterate_client_batches(client_features, client_labels, batch_size, seed)
    for itr in range(local_epochs):
        model.train()
        for batch_features, batch_labels in batches:
            train_step = local_sgd_step(model, optimizer, batch_features, batch_labels)

    return model.state_dict()

# Step 11 - clone_model_state
import copy
def clone_model_state(model):
    # TODO: Copy a model's parameters into a state dict of detached, cloned tensors.
    res = {}
    cpy = copy.deepcopy(model.state_dict())
    for k, v in cpy.items():
        res[k] = v

    return cpy

# Step 12 - load_model_state
import torch
import torch.nn as nn

def load_model_state(model, state_dict):
    # TODO: Load a state dict of parameters back into a model.
    model.load_state_dict(state_dict)
    return model

# Step 13 - initialize_global_state
def initialize_global_state(input_size, hidden_size, num_classes, seed):
    # TODO: seed torch, build a fresh MLP, and return its cloned starting state dict
    torch.manual_seed(seed)
    model = build_mlp_classifier(input_size, hidden_size, num_classes)
    model_copy = clone_model_state(model)
    # print (model.state_dict().keys())
    return model_copy

# Step 14 - add_state_dicts
import collections
def add_state_dicts(state_a, state_b):
    # TODO: return a new state dict with elementwise sums per matching key
    agg_state_dict = collections.defaultdict()
    for k, v in state_a.items():
        agg_state_dict[k] = state_a[k] + state_b[k]

    return agg_state_dict

# Step 15 - scale_state_dict
def scale_state_dict(state_dict, weight):
    # TODO: return a new state dict with each tensor multiplied by weight
    import collections 
    dct = collections.defaultdict()
    for k, v in state_dict.items():
        dct[k] = state_dict[k]*weight

    return dct

# Step 16 - aggregate_weighted_average
def aggregate_weighted_average(client_states, client_sample_counts):
    # TODO: combine client state dicts into a sample-weighted FedAvg average
    import collections
    dct = scale_state_dict(client_states[0], client_sample_counts[0])
    total_wt = client_sample_counts[0]
    for i in range(1, len(client_sample_counts)):
        scaled_sd = scale_state_dict(client_states[i], client_sample_counts[i])
        total_wt += client_sample_counts[i]
        dct = add_state_dicts(dct, scaled_sd)

    return scale_state_dict(dct, 1.0/total_wt)

# Step 17 - select_round_clients
def select_round_clients(num_clients, client_fraction, seed):
    # TODO: pick max(1, round(client_fraction*num_clients)) distinct client indices
    import numpy
    numpy.random.seed(seed)
    indices = numpy.arange(num_clients)

    return sorted(np.random.choice(indices, max(1, round(client_fraction * num_clients)), replace=False).tolist())

# Step 18 - run_communication_round
def run_communication_round(global_state, client_partitions, selected_clients, model_config, local_epochs, batch_size, learning_rate, seed):
    # TODO: train each selected client from the global state, then weighted-average their states
    

    # print (client_partitions[0])  
    model_lst = []  
    weights = []
    for i, client in enumerate(selected_clients):
        model = build_mlp_classifier(model_config['input_size']
                                    , model_config['hidden_size']
                                    , model_config['num_classes']
                                    )

        model = load_model_state(model, global_state)
        model_dct = train_client_local(model
                                        , client_partitions[i][0]
                                        , client_partitions[i][1]
                                        , local_epochs
                                        , batch_size
                                        , learning_rate
                                        , seed
                                        )
        
        model_lst.append(model_dct)
        weights.append(client_partitions[i][1].shape[0])

    return aggregate_weighted_average(model_lst, weights)

# Step 19 - evaluate_accuracy
def evaluate_accuracy(model, test_features, test_labels):
    # TODO: run a no-grad forward pass and return the fraction of correct argmax predictions
    torch.no_grad()
    logits = model(test_features)
    y_pred =torch.argmax(logits, axis=1)

    correct = (y_pred == test_labels).float()
    return correct.mean().item()

# Step 20 - run_fedavg
def run_fedavg(client_partitions, test_features, test_labels, model_config, num_rounds, client_fraction, local_epochs, batch_size, learning_rate, seed):
    # TODO: init global state, then loop rounds: select clients, run round, evaluate.

    global_state = initialize_global_state(model_config['input_size']
                                            , model_config['hidden_size']
                                            , model_config['num_classes']
                                            , seed
                                            )
    acc_lst = []
    new_global_state = global_state
    for itr in range(num_rounds):
        
        selected_clients = select_round_clients(len(client_partitions), client_fraction, seed)
        new_global_state = run_communication_round(new_global_state
                                , client_partitions
                                , selected_clients
                                , model_config
                                , local_epochs
                                , batch_size
                                , learning_rate
                                , seed
                                )

        model = build_mlp_classifier(model_config['input_size']
                                        , model_config['hidden_size']
                                        , model_config['num_classes']
                                    )
        model = load_model_state(model, new_global_state)

        accuracy = evaluate_accuracy(model, test_features, test_labels)
        acc_lst.append(accuracy)

    return model, acc_lst

# Step 21 - train_centralized_baseline
def train_centralized_baseline(train_features, train_labels, test_features, test_labels, model_config, num_epochs, batch_size, learning_rate, seed):
    # TODO: train the MLP on pooled data with SGD and return test accuracy
    model = build_mlp_classifier(model_config['input_size']
                                    , model_config['hidden_size']
                                    , model_config['num_classes']
                                )

    optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
    for epoch in range(num_epochs):
        lst= iterate_client_batches(train_features, train_labels, batch_size, seed)

        for i, (batch_features, batch_labels) in enumerate(lst):
            loss = local_sgd_step(model, optimizer, batch_features, batch_labels)


    return evaluate_accuracy(model, test_features, test_labels)

# Step 22 - run_fedavg_iid
def run_fedavg_iid(train_features, train_labels, test_features, test_labels, model_config, num_clients, num_rounds, client_fraction, local_epochs, batch_size, learning_rate, seed):
    # TODO: partition the data IID across clients, then run FedAvg and return the accuracy curve
    
    lst = partition_data_iid(train_features, train_labels, num_clients, seed)

    model, acc_lst = run_fedavg(lst, test_features, test_labels, model_config, num_rounds, client_fraction, local_epochs, batch_size, learning_rate, seed)
    return acc_lst

# Step 23 - run_fedavg_non_iid
def run_fedavg_non_iid(train_features, train_labels, test_features, test_labels, model_config, num_clients, shards_per_client, num_rounds, client_fraction, local_epochs, batch_size, learning_rate, seed):
    # TODO: partition data non-IID across clients, then run the full FedAvg loop

    lst = partition_data_non_iid(train_features, train_labels, num_clients, shards_per_client, seed)

    model, acc_lst = run_fedavg(lst, test_features, test_labels, model_config, num_rounds, client_fraction, local_epochs, batch_size, learning_rate, seed)
    return model, acc_lst

# Step 24 - compute_non_iid_gap
def compute_non_iid_gap(iid_accuracies, non_iid_accuracies):
    # TODO: read the final accuracy from each curve and return iid_final, non_iid_final, gap
    dct= {}
    dct['iid_final'] = iid_accuracies[-1]
    dct['non_iid_final'] = non_iid_accuracies[-1]
    dct['gap'] = iid_accuracies[-1] - non_iid_accuracies[-1]
    return dct

# Step 25 - rounds_to_target_vs_local_epochs
def rounds_to_target_vs_local_epochs(client_partitions, test_features, test_labels, model_config, local_epochs_list, target_accuracy, num_rounds, client_fraction, batch_size, learning_rate, seed):
    # TODO: for each E, run FedAvg and find the first round index reaching target_accuracy
    import collections
    dct = {}
    for e in local_epochs_list:
        model, acc_lst = run_fedavg(client_partitions
                                    , test_features
                                    , test_labels
                                    , model_config
                                    , num_rounds
                                    , client_fraction
                                    , e
                                    , batch_size
                                    , learning_rate
                                    , seed
                                    )

        # print (acc_lst)
        for i, elem in enumerate(acc_lst):
            if elem >= target_accuracy:
                dct[e] = i
                break
        else:
            dct[e] = None

        # dct[e]=0
    return dct

# Step 26 - accuracy_vs_client_fraction
def accuracy_vs_client_fraction(client_partitions, test_features, test_labels, model_config, client_fraction_list, num_rounds, local_epochs, batch_size, learning_rate, seed):
    # TODO: for each fraction, run FedAvg and record the final test accuracy
    
    dct = {}
    for client_fraction in client_fraction_list:
        model, acc = run_fedavg(client_partitions
                                , test_features
                                , test_labels
                                , model_config
                                , num_rounds
                                , client_fraction
                                , local_epochs
                                , batch_size
                                , learning_rate
                                , seed
                                )
        dct[client_fraction] = acc[-1]

    return dct

