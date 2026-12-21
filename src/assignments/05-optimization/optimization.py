import numpy as np, sklearn.datasets

import matplotlib.pyplot as plt

import sys
sys.path.insert(
    0,
    r"../02-shallow-neural-network"
)

from shallow_nn import plot_decision_boundary
sys.path.insert(
    0,
    r"../01-logistic-regression"
)
from logistic_regression import initialize, optimize, predict as logistic_predict   
from logistic_regression import propagate as logistic_propagate

sys.path.insert(
    0,
    r"../03-deep-neural-nn"
)
from deep_nn import L_model_forward,L_model_backward,sigmoid,relu,L_layer_model,predict,update_parameters

from deep_nn import cost_function_plot,accuracy_plot,flatten_grads,flatten_parame,compute_cost
from deep_nn import linear_forward,linear_activation_forward,linear_backward

import numpy as np, sklearn.datasets
import time

def train_cost_function_plot(history,title=None):
    horizontal = np.arange(1, len(history["cost_list"]) + 1)
    plt.plot(horizontal, history["cost_list"], label=title)

def initialize_parameters_deep(layer_dims,seed=None,method="He"):
    parameters = {}

    if (seed != None):
        np.random.seed(seed)
    else:
        np.random.seed(3)

    for l in range(1,len(layer_dims)):

        if method == 'He':
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

    return parameters # 

def random_mini_batches(X, Y, mini_batch_size, seed):
    # X=(n^[0],m) Y = (1,m)
    np.random.seed(seed)
    m=X.shape[1]
    count = int(m/mini_batch_size)
    indices = np.random.permutation(m)
    X_mini_batch=[]
    Y_mini_batch=[]

    

    for i in range(count):

            X_shuffled=X[:,indices][:,mini_batch_size*i:mini_batch_size*(i+1)]
            Y_shuffled=Y[:,indices][:,mini_batch_size*i:mini_batch_size*(i+1)]

            X_mini_batch.append(X_shuffled)
            Y_mini_batch.append(Y_shuffled)

    if m % mini_batch_size != 0:  
        X_shuffled=X[:,indices][:,mini_batch_size*count:]
        Y_shuffled=Y[:,indices][:,mini_batch_size*count:]

        X_mini_batch.append(X_shuffled)
        Y_mini_batch.append(Y_shuffled)

    return X_mini_batch,Y_mini_batch # X_mini_batch =((n,mini_batch_size),(n,mini_batch_size), ... (n,mod) )



#전체 모델 
def mini_batch_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,parameters=None,time_limit=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
        "epoch_time":[],
        "mini_batch_cost_list": [],
    }
    total_start=time.time()

    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    update_count=0

    for epoch in range(epoch_num_iterations):

        if time_limit != None:
            if time.time() - total_start >= time_limit:
                    break
        
        epoch_loss_sum=0
        start = time.time()
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):

            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            if update_count <200:
                history["mini_batch_cost_list"].append(mini_batch_cost)

            parameters=update_parameters(parameters,grads,learning_rate)

            update_count+=1

        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))
        end = time.time()
        history["epoch_time"].append(end-total_start)

    total_end=time.time()
    history["total_time"] = time.time() - total_start
    history["total_epoch"] = len(history["cost_list"])

    print("학습 걸린 시간: " + str((total_end-total_start))+" s")
    print("총 업데이트 횟수: ",update_count)
    return parameters, history

def history_to_mini_print(history,title=None):

    if title == None:
        print("100회 훈련 비용: ", history["cost_list"][99])
        print("최종 시험 정확도: ",history["test_cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("dev 정확도: ",history["test_accuracy"][-1])
        print("\n")


    if title != None:
        print(title,"100회 훈련 비용: ", history["cost_list"][99])
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"dev 정확도: ",history["test_accuracy"][-1])
        print("\n")

    return ""


def history_to_mini_print_equal(history,title=None):

    if title == None:
        print("최종 epoch 횟수", history["total_epoch"])
        print("100회 훈련 비용: ", history["cost_list"][99])
        print("최종 시험 정확도: ",history["test_cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])

        print("\n")


    if title != None:
        print(title,"최종 epoch 횟수", history["total_epoch"])
        print(title,"100회 훈련 비용: ", history["cost_list"][99])
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print("\n")

    return ""

def mini_batch_time_plot(history_300, history_64, history_1):

    plt.plot(history_300["epoch_time"],
             history_300["cost_list"],
             label="Mini-batch size = 300")

    plt.plot(history_64["epoch_time"],
             history_64["cost_list"],
             label="Mini-batch size =64")

    plt.plot(history_1["epoch_time"],
             history_1["cost_list"],
             label="Mini-batch size =1")

    plt.xlabel("Training Time ")
    plt.ylabel("Training Cost")
    plt.title("Training time & cost ")

    plt.legend()
    plt.grid(True)
    plt.yscale("log")

def mini_batch_update_cost_plot(history_300, history_64):

    updates = np.arange(1, 201)

    plt.plot(updates,
             history_300["mini_batch_cost_list"],
             label="Batch GD (300)")

    plt.plot(updates,
             history_64["mini_batch_cost_list"],
             label="Mini-batch GD (64)")

    plt.xlabel("Number of Updates")
    plt.ylabel("Mini-batch Cost")


    plt.legend()
    plt.grid(True)

    #가중 평균 
def weighted_average(theta,beta,v_list=None):
    # theta =(n^[l],n^[l-1])
    total_t= len(theta)
    if v_list is None:
        v_list=[]
        v=0
        for i in range(total_t):
            v=(beta * v) + ((1-beta) *theta[i])
            v_list.append(v)

    else: 
        v_list=(beta * v_list) + ((1-beta) *theta)

    return np.array(v_list)# v=(n^[l],n^[l-1])
            



def weighted_average_correction(theta,beta,v_list=None,t=None):
    # theta =(n^[l],n^[l-1])
    total_t= len(theta)
    if v_list is None:
        v_list=[]
        v=0
        for i in range(total_t):
            t=i+1
            v=(beta * v) + ((1-beta) *theta[i])
            v_corr=v/(1-beta**t)
            v_list.append(v_corr)
        return v_list # v_corr=(n^[l],n^[l-1])
    else: 
        v_list=(beta * v_list) + ((1-beta) *theta)
        v_corr=v_list/(1-beta**t)

        return np.array(v_list),v_corr # v_corr=(n^[l],n^[l-1])


def average_to_print(v_list,title=None):

    if title == None:
        print("가중 평균 1일: ", v_list[0])
        print("가중 평균 10일: ",v_list[9])
        print("가중 평균 50일: ",v_list[49])
        print("가중 평균 200일: ",v_list[199])
        print("\n")


    if title != None:
        print(title,"가중 평균 1일: ", v_list[0])
        print(title,"가중 평균 10일: ",v_list[9])
        print(title,"가중 평균 50일: ",v_list[49])
        print(title,"가중 평균 200일: ",v_list[199])
        print("\n")
    return ""

def v_init(parameters):
    #W=[(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])]
    L = len(parameters) // 2
    v_list={}
    for i in range(1, L+1):
        v_list[f"dW{i}"] = np.zeros_like(parameters[f"W{i}"])
        v_list[f"db{i}"] = np.zeros_like(parameters[f"b{i}"])
    
    return v_list # V=[(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])]


def plot_weight_average(days,theta,v_05,v_09,v_098,v_098_corr):

    plt.scatter(days, theta, s=10, color="gray", alpha=0.4, label="theta")

    plt.plot(days, v_05, label="beta=0.5")
    plt.plot(days, v_09, label="beta=0.9")
    plt.plot(days, v_098, label="beta=0.98")
    plt.plot(days, v_098_corr, label="beta=0.98 correction")

    plt.xlabel("Days")
    plt.ylabel("Temperature")
    plt.legend()
    plt.grid(alpha=0.3)

#가중치 업데이트
def update_momentum_parameters(parameters, grads, learning_rate,beta,v_list):
    L = len(parameters) // 2

    for i in range (1,L+1):
        v_list[f"dW{i}"]=weighted_average(grads[f"dW{i}"],beta,v_list[f"dW{i}"])
        v_list[f"db{i}"]=weighted_average(grads[f"db{i}"],beta,v_list[f"db{i}"])
        parameters[f"W{i}"]=  parameters[f"W{i}"] - learning_rate * v_list[f"dW{i}"]
        parameters[f"b{i}"]=  parameters[f"b{i}"] - learning_rate * v_list[f"db{i}"]

    return parameters,v_list 
    #W=[(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])] ,v_list = [(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])]


#전체 모델 
def mini_batch_momentum_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,beta,parameters=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    epoch_loss_sum=0
    start = time.perf_counter()
    update_count=0
    v_list=v_init(parameters)
    for epoch in range(epoch_num_iterations):
        epoch_loss_sum=0
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):


            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            update_count+=1
            parameters,v_list=update_momentum_parameters(parameters,grads,learning_rate,beta,v_list)

        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))

    end = time.perf_counter()
    return parameters, history

def update_RMSprop_parameters(parameters, grads, learning_rate,beta_2,epsilon,s_list):
    L = len(parameters) // 2
    
    for i in range (1,L+1):
        
        s_list[f"dW{i}"]=weighted_average(grads[f"dW{i}"]**2,beta_2,s_list[f"dW{i}"])
        s_list[f"db{i}"]=weighted_average(grads[f"db{i}"]**2,beta_2,s_list[f"db{i}"]) 
        parameters[f"W{i}"]=  (parameters[f"W{i}"] - learning_rate * (grads[f"dW{i}"]) / (np.sqrt(s_list[f"dW{i}"])+epsilon))
        parameters[f"b{i}"]=  (parameters[f"b{i}"] - learning_rate * (grads[f"db{i}"]) / (np.sqrt(s_list[f"db{i}"])+epsilon))

    return parameters,s_list     
    #W=[(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])] ,v_list = [(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])]


def mini_batch_RMSprop_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,beta,epsilon,parameters=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    epoch_loss_sum=0
    start = time.perf_counter()
    update_count=0
    s_list=v_init(parameters)
    for epoch in range(epoch_num_iterations):

        epoch_loss_sum=0
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):

            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]
            update_count+=1

            parameters,s_list=update_RMSprop_parameters(parameters,grads,learning_rate,beta,epsilon,s_list)


        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)

        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))

    end = time.perf_counter()
    return parameters, history


def update_adam_parameters(parameters, grads,learning_rate,beta,beta_2,epsilon, v_list,s_list,update_count):
    L = len(parameters) // 2

    for i in range (1,L+1):
        v_list[f"dW{i}"],v_c_w=weighted_average_correction(grads[f"dW{i}"],beta,v_list[f"dW{i}"],update_count)
        v_list[f"db{i}"],v_c_b=weighted_average_correction(grads[f"db{i}"],beta,v_list[f"db{i}"],update_count)
        
        s_list[f"dW{i}"],s_c_w=weighted_average_correction(grads[f"dW{i}"]**2,beta_2,s_list[f"dW{i}"],update_count)
        s_list[f"db{i}"],s_c_b=weighted_average_correction(grads[f"db{i}"]**2,beta_2,s_list[f"db{i}"],update_count)  
        parameters[f"W{i}"]=  parameters[f"W{i}"] - learning_rate * ( v_c_w / (np.sqrt(s_c_w)+epsilon))
        parameters[f"b{i}"]=  parameters[f"b{i}"] - learning_rate *(  v_c_b / (np.sqrt(s_c_b)+epsilon))

    return parameters,v_list,s_list 
    #W=[(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])] ,v_list = [(n^[1],n^[0]),(n^[2],n^[1]),... (n^[L],n^[L-1])]


def mini_batch_adam_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,beta,beta_2,epsilon,parameters=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    
    epoch=0
    epoch_t_list=[]
    epoch_loss_sum=0

    start = time.perf_counter()
    update_count=0
    v_list=v_init(parameters)
    s_list=v_init(parameters)
    for epoch in range(epoch_num_iterations):

        epoch_loss_sum=0
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):
            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)
            update_count+=1

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            parameters,v_list,s_list=update_adam_parameters(
                parameters,grads,learning_rate,
                beta,beta_2,epsilon,
                v_list,s_list,update_count
            )


        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))

    end = time.perf_counter()
    return parameters, history

def make_field(n, seed, flip=0.10, amp=0.25, freq=4.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.8, 0.8, size=(n, 2))
    y = (X[:, 1] > amp * np.sin(freq * X[:, 0]) + 0.05).astype(int)
    y = np.where(rng.random(n) < flip, 1 - y, y)
    return X.T, y.reshape(1, -1)

def history_to_print_op(history,title=None):


    if title == None:
        print("1000회 훈련 비용: ", history["cost_list"][999])
        print("최종 훈련 비용: ", history["cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("dev 정확도: ",history["test_accuracy"][-1])
        print("\n")


    if title != None:
        print(title,"1000회 훈련 비용: ", history["cost_list"][999])
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"dev 정확도: ",history["test_accuracy"][-1])
        print("\n")

    return ""

def history_to_print_4_3_data(history,title=None):


    if title == None:
        print("500회 훈련 비용: ", history["cost_list"][499])
        print("최종 훈련 비용: ", history["cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("마지막 1,000 epoch 비용의 최솟값: ", min(history["cost_list"][-1000:]))
        print("마지막 1,000 epoch 비용의 최솟값: ", max(history["cost_list"][-1000:]))
        print("\n")


    if title != None:
        print(title,"500회 훈련 비용: ", history["cost_list"][499])
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"마지막 1,000 epoch 비용의 최솟값: ", min(history["cost_list"][-1000:]))
        print(title,"마지막 1,000 epoch 비용의 최솟값: ", max(history["cost_list"][-1000:]))
        print("\n")

    return ""

def learning_rate_decay_epoch(lr_0,epoch,decay_rate):

    lr=lr_0/(1+decay_rate*epoch)

    return lr # lr=()


def mini_batch_decay_epoch_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,decay_rate,parameters=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    epoch_loss_sum=0
    seed=11
    lr_0=learning_rate
    for epoch in range(epoch_num_iterations):

        epoch_loss_sum=0
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):


            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            parameters=update_parameters(parameters,grads,learning_rate)


        #1 에포크 후 비용계산
        learning_rate=learning_rate_decay_epoch(lr_0,epoch+1,decay_rate)
        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))

    return parameters, history    


def learning_rate_decay_epoch_fl(lr_0,epoch,decay_rate):

    lr=lr_0/(1+decay_rate*np.floor(epoch/1000))

    return lr # lr=()

def mini_batch_decay_epoch_fl_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,decay_rate,parameters=None):
    #X=(n^[0],m) Y = (1,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep(layer_dims)
    else:
          parameters = {
              key: value.copy()
              for key, value in parameters.items()
          }

    history = {
        "cost_list": [],
        "test_cost_list": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "accuracy_iterations":[],
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = compute_cost(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    epoch_loss_sum=0

    lr_0=learning_rate
    for epoch in range(epoch_num_iterations):

        epoch_loss_sum=0
        seed = 10 + (epoch + 1)
        X_mini,Y_mini=random_mini_batches(X,Y,mini_batch_size,seed)
        count=len(X_mini)

        #미니 배치
        for i in range(count):


            AL,ZL,caches=L_model_forward(X_mini[i], parameters)
            grads=L_model_backward(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            parameters=update_parameters(parameters,grads,learning_rate)


        #1 에포크 후 비용계산
        learning_rate=learning_rate_decay_epoch_fl(lr_0,epoch+1,decay_rate)
        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict(parameters, X)
        predict_test = predict(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == Y))
        history["test_accuracy"].append(np.mean(predict_test == Y_test))

    return parameters, history    

def history_to_print_lr_decay(history,title=None):


    if title == None:
        print("최종 훈련 비용: ", history["cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("마지막 1,000 epoch 비용의 최솟값: ", min(history["train_accuracy"][-1000:]))
        print("마지막 1,000 epoch 비용의 최대값: ", max(history["train_accuracy"][-1000:]))
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("dev 정확도: ",history["test_accuracy"][-1])
        print("\n")


    if title != None:
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"마지막 1,000 epoch 비용의 최솟값: ", min(history["cost_list"][-1000:]))
        print(title,"마지막 1,000 epoch 비용의 최대값: ", max(history["cost_list"][-1000:]))
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"dev 정확도: ",history["test_accuracy"][-1])
        print("\n")

    return ""

def plot_last_epochs(history1, history2, n=1000):

    total = len(history1["cost_list"])
    epochs = np.arange(total + 1)[1:][-n:]

    plt.plot(epochs, history1["cost_list"][-n:], label="No Decay")
    plt.plot(epochs, history2["cost_list"][-n:], label="Step Decay")

    plt.xlabel("Epoch")
    plt.ylabel("Cost")
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

def main():
    np.random.seed(3)
    train_X, train_Y = sklearn.datasets.make_moons(n_samples=300, noise=.2)
    np.random.seed(4)
    dev_X,   dev_Y   = sklearn.datasets.make_moons(n_samples=1000, noise=.2)
    train_X, dev_X = train_X.T, dev_X.T
    train_Y, dev_Y = train_Y.reshape(1, -1), dev_Y.reshape(1, -1)
    layer_dims = [2, 5, 2, 1]

    def mini_batch_experiment():
        #mini-batch



        X_mini_batch,Y_mini_batch =random_mini_batches(train_X,train_Y,64,3)


        print("배치 개수:", len(X_mini_batch))
        print("각 배치 크기:", [x.shape for x in X_mini_batch])

        parameters_300,history_300=mini_batch_L_layer_model(train_X,train_Y,layer_dims,1000,0.01,dev_X,dev_Y,300)
        history_to_mini_print(history_300,title="mini-batch 300: ")

        parameters_64,history_64=mini_batch_L_layer_model(train_X,train_Y,layer_dims,1000,0.01,dev_X,dev_Y,64)
        history_to_mini_print(history_64,title="mini-batch 64: ")

        parameters_1,history_1=mini_batch_L_layer_model(train_X,train_Y,layer_dims,1000,0.01,dev_X,dev_Y,1)
        history_to_mini_print(history_1,title="mini-batch 1: ")

        parameters_300_equ,history_300_equ=mini_batch_L_layer_model(train_X,train_Y,layer_dims,99999,0.01,dev_X,dev_Y,300,time_limit=history_1["total_time"])
        history_to_mini_print_equal(history_300_equ,title="mini-batch 300 동일시간: ")

        parameters_64_equ,history_64_equ=mini_batch_L_layer_model(train_X,train_Y,layer_dims,99999,0.01,dev_X,dev_Y,64,time_limit=history_1["total_time"])
        history_to_mini_print_equal(history_64_equ,title="mini-batch 64 동일시간: ")


        mini_batch_time_plot(history_300_equ,history_64_equ,history_1)
        plt.show()

        mini_batch_update_cost_plot(history_300, history_64)
        plt.show()
    
    mini_batch_experiment()

    # 가중 평균
    def weighted_average_experiment():
        np.random.seed(0)
        days  = np.arange(1, 366)
        true  = 12 - 8 * np.cos(2 * np.pi * days / 365)
        theta = true + 3 * np.random.randn(365)

        average_to_print(true,title="true")

        average_to_print(theta,title="theta")

        v_05=weighted_average(theta,0.5)
        average_to_print(v_05,title="beta=0.5")

        v_09=weighted_average(theta,0.9)
        average_to_print(v_09,title="beta=0.9")

        v_098=weighted_average(theta,0.98)
        average_to_print(v_098,title="beta=0.98")
        v_corr=weighted_average_correction(theta,0.98)
        average_to_print(v_corr,title="beta=0.98 ,correction")

        plot_weight_average(days,theta,v_05,v_09,v_098,v_corr)
        plt.show()
    
    weighted_average_experiment()

    def optimize_experiment():
        parameters_lr_00007,history_00007=mini_batch_L_layer_model(train_X,train_Y,layer_dims,5000,0.0007,dev_X,dev_Y,64)
        history_to_print_op(history_00007,title="GD lr=0.0007: ")
        train_cost_function_plot(history_00007,title='GD lr=0.0007')

        parameters_momentum,history_momentum=mini_batch_momentum_L_layer_model(train_X,train_Y,layer_dims,5000,0.0007,dev_X,dev_Y,64,0.9)
        history_to_print_op(history_momentum,title="momentum lr=0.0007: ")
        train_cost_function_plot(history_momentum,title='momentum')

        parameters_RMS,history_RMS=mini_batch_RMSprop_L_layer_model(train_X,train_Y,layer_dims,5000,0.0007,dev_X,dev_Y,64,0.999,1e-8)
        history_to_print_op(history_RMS,title="RMSprop lr=0.0007: ")
        train_cost_function_plot(history_RMS,title='RMSprop')

        parameters_adam,history_adam=mini_batch_adam_L_layer_model(train_X,train_Y,layer_dims,5000,0.0007,dev_X,dev_Y,64,0.9,0.999,1e-8)
        history_to_print_op(history_adam,title="adam lr=0.0007: ")
        train_cost_function_plot(history_adam,title='adam')


        parameters_lr_01,history_01=mini_batch_L_layer_model(train_X,train_Y,layer_dims,5000,0.1,dev_X,dev_Y,64)
        history_to_print_op(history_01,title="GD lr=0.1: ")
        train_cost_function_plot(history_01,title='GD lr=0.1')
        plt.legend()
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()

        parameters_momentum_01,history_momentum_01=mini_batch_momentum_L_layer_model(train_X,train_Y,layer_dims,5000,0.1,dev_X,dev_Y,64,0.9)
        history_to_print_op(history_momentum_01,title="momentum lr=0.1: ")
        plt.figure(figsize=(15, 4))

        models = [
            (parameters_lr_00007, "GD lr=0.0007"),
            (parameters_adam, "Adam lr=0.0007"),
            (parameters_lr_01, "GD lr=0.1"),
        ]

        for panel, (params, title) in enumerate(models, start=1):
            plt.subplot(1, 3, panel)

            plot_decision_boundary(
                lambda X_grid: predict(params, X_grid),
                train_X,
                train_Y,
                title=title,
            )

            plt.xlabel("x1")
            plt.ylabel("x2")

        plt.tight_layout()
        plt.show()



    def optimize_regular_experiment():
        train_X_fi, train_Y_fi = make_field(150,  0)
        dev_X_fi,   dev_Y_fi   = make_field(1000, 1)
        test_X_fi,  test_Y_fi  = make_field(1000, 2)

        
        A_train = train_X_fi.copy()
        A_train[0] *= 100
        layer_dims_fi = [2, 20, 3, 1]
    
        parameters_adam_4_3,history_adam_4_3=mini_batch_adam_L_layer_model(A_train,train_Y_fi,layer_dims_fi,10000,0.003,dev_X_fi,dev_Y_fi,150,0.9,0.999,1e-8)
        history_to_print_4_3_data(history_adam_4_3,title="정규화 x adam: ")
        train_cost_function_plot(history_adam_4_3,title='regular x adam')

        parameters_lr_0003_4_3,history_lr_0003_4_3=mini_batch_L_layer_model(A_train,train_Y_fi,layer_dims_fi,10000,0.003,dev_X_fi,dev_Y_fi,150)
        history_to_print_4_3_data(history_lr_0003_4_3,title="정규화 x gd: ")
        train_cost_function_plot(history_lr_0003_4_3,title='regular x gd')
    
        A_train_regular= (A_train-A_train.mean(axis=1, keepdims=True))/ A_train.std(axis=1, keepdims=True)

        parameters_adam_re,history_adam_re=mini_batch_adam_L_layer_model(A_train_regular,train_Y_fi,layer_dims_fi,10000,0.003,dev_X_fi,dev_Y_fi,150,0.9,0.999,1e-8)
        history_to_print_4_3_data(history_adam_re,title="정규화 o adam: ")
        train_cost_function_plot(history_adam_re,title='regular 0 adam')

        parameters_lr_0003_re,history_lr_0003_re=mini_batch_L_layer_model(A_train_regular,train_Y_fi,layer_dims_fi,10000,0.003,dev_X_fi,dev_Y_fi,150)
        history_to_print_4_3_data(history_lr_0003_re,title="정규화 o gd: ")
        train_cost_function_plot(history_lr_0003_re,title='regular 0 gd')
        plt.legend()
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()
    
    optimize_experiment()
    optimize_regular_experiment()

    def lr_decay_experimemt():
        np.random.seed(3)
        train_X, train_Y = sklearn.datasets.make_moons(n_samples=300, noise=.2)
        np.random.seed(4)
        dev_X,   dev_Y   = sklearn.datasets.make_moons(n_samples=1000, noise=.2)
        train_X, dev_X = train_X.T, dev_X.T
        train_Y, dev_Y = train_Y.reshape(1, -1), dev_Y.reshape(1, -1)


        parameters_lr,history_lr=mini_batch_L_layer_model(train_X,train_Y,layer_dims,5000,0.1,dev_X,dev_Y,64)
        history_to_print_lr_decay(history_lr,title="gd: ") 
        train_cost_function_plot(history_lr,title='gd')

        parameters_lr_decay,history_lr_decay=mini_batch_decay_epoch_L_layer_model(train_X,train_Y,layer_dims,5000,0.1,dev_X,dev_Y,64,1)
        history_to_print_lr_decay(history_lr_decay,title="lr decay: ")
        train_cost_function_plot(history_lr_decay,title='lr decay')

        parameters_lr_decay_fl,history_decay_fl=mini_batch_decay_epoch_fl_L_layer_model(train_X,train_Y,layer_dims,5000,0.1,dev_X,dev_Y,64,1)
        history_to_print_lr_decay(history_decay_fl,title="lr decay fl: ")
        train_cost_function_plot(history_decay_fl,title='lr decay floor')
        plt.legend()
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()

        plot_last_epochs(history_lr, history_decay_fl, 1000)
        plt.show()
    
    lr_decay_experimemt()


if __name__ == "__main__":
    main()