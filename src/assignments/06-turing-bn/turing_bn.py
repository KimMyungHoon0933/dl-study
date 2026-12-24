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

sys.path.insert(
    0,
    r"../05-optimization"
)
from optimization import train_cost_function_plot, initialize_parameters_deep,random_mini_batches

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def one_hot(y, C):
    y = y.reshape(-1)
    m = y.shape[0]
    Y = np.zeros((C, m))

    Y[y, np.arange(m)] = 1

    return Y


def softmax(Z):
    n=Z.shape[1]
    A = np.zeros_like(Z, dtype=float)
    total=0
    Z=Z-np.max(Z,axis=0, keepdims=True)
    for i in range(n): 

        t=np.exp(Z[:,i:i+1])
        total=np.sum(t)
        A[:,i:i+1]=t/total

    return A

def softmax_no_max_minus(Z):
    n=Z.shape[1]
    A = np.zeros_like(Z, dtype=float)
    total=0

    for i in range(n): 

        t=np.exp(Z[:,i:i+1])
        total=np.sum(t)
        A[:,i:i+1]=t/total

    return A

def compute_cost_cross(ZL,Y):
    ZL=ZL-np.max(ZL,axis=0, keepdims=True)
    t=np.exp(ZL)
    sum_t=np.sum(t,axis=0,keepdims=True)
    log_sum_t=np.log(sum_t)
    yk_zk=Y*Z
    yk_zk_sum=np.sum(yk_zk,axis=0,keepdims=True)
    
    L=log_sum_t-yk_zk_sum
    return L
    

#모델 역전파 
def L_model_backward_muticlass(ZL, Y, caches):
     #ZL= (n^L,m)  Y= (1,m)
    grads={}
    L= len(caches)

    AL=softmax(ZL)

    dZ = AL - Y
    dA_prev, dW, db = linear_backward(dZ, caches[f"{L}"])

    grads[f"dA{L-1}"] = dA_prev
    grads[f"dW{L}"] = dW
    grads[f"db{L}"] = db

    for i in range(L-1, 0, -1):
        cache=caches[f"{i}"]
        activation=cache["activation"]
        dA_prev ,dW,db=linear_activation_backward(dA_prev,cache,activation)
        grads[f"dA{i-1}"]=dA_prev
        grads[f"dW{i}"]=dW
        grads[f"db{i}"]=db

    
    return grads #dW=(n^[l],n^[l-1]) db=(n^[l],1)

    


def predict_muti_class(parameters, X):
    _, ZL, _ = L_model_forward(X, parameters)

    prediction = np.argmax(ZL, axis=0)

    return prediction

def mini_batch_muticlass_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,parameters=None,time_limit=None):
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

    y = np.argmax(Y, axis=0)
    y_test = np.argmax(Y_test, axis=0)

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
            grads=L_model_backward_muticlass(ZL, Y_mini[i], caches)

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


        predict_train = predict_muti_class(parameters, X)
        predict_test = predict_muti_class(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == y))
        history["test_accuracy"].append(np.mean(predict_test == y_test))
        end = time.time()
        history["epoch_time"].append(end-total_start)

    total_end=time.time()
    history["total_time"] = time.time() - total_start
    history["total_epoch"] = len(history["cost_list"])

    print("학습 걸린 시간: " + str((total_end-total_start))+" s")
    print("총 업데이트 횟수: ",update_count)
    return parameters, history

def main():
    digits = load_digits()
    X, y = digits.data, digits.target                    # (1797, 64), (1797,)

    X_rest, X_te, y_rest, y_te = train_test_split(
        X, y, test_size=360, random_state=0, stratify=y)
    X_tr, X_dv, y_tr, y_dv = train_test_split(
        X_rest, y_rest, test_size=360, random_state=0, stratify=y_rest)

    train_X, dev_X, test_X = X_tr.T / 16.0, X_dv.T / 16.0, X_te.T / 16.0  # (64, 1077), (64, 360), (64, 360)
    train_y, dev_y, test_y = y_tr.reshape(1, -1), y_dv.reshape(1, -1), y_te.reshape(1, -1)
 
    train_y=one_hot(train_y,10)
    dev_y=one_hot(dev_y,10)
    test_y=one_hot(test_y,10)

    print("test 데이터셋 shape: ",train_y.shape)

    def experiment_softmax():

        Z=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
        A=softmax(Z)
        print(np.sum(A,axis=0))
        
        Z_no=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
        A_no=softmax_no_max_minus(Z_no)
        print(np.sum(A_no,axis=0))

        layer_dims = [64, 10]

        parameters,history=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,1000,0.01,dev_X,dev_y,300)

        print(history["test_accuracy"][-1])
        return ""
    experiment_softmax()





if __name__ == "__main__":
    main()