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
from logistic_regression import model

sys.path.insert(
    0,
    r"../03-deep-neural-nn"
)
from deep_nn import L_model_forward,L_model_backward,sigmoid,relu,L_layer_model,predict,update_parameters

from deep_nn import cost_function_plot,accuracy_plot,flatten_grads,flatten_parame,compute_cost
from deep_nn import linear_forward,linear_activation_forward,linear_backward,linear_activation_backward

import numpy as np, sklearn.datasets
import time

from utils.grad_check import grad_check

sys.path.insert(
    0,
    r"../05-optimization"
)
from optimization import train_cost_function_plot, initialize_parameters_deep,random_mini_batches,weighted_average

from optimization import mini_batch_adam_L_layer_model,train_cost_function_plot

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def one_hot(y, C):
    # Y= (1,m)
    y = y.reshape(-1)
    m = y.shape[0]
    Y = np.zeros((C, m))

    Y[y, np.arange(m)] = 1

    return Y # Y = (c,m)


def softmax(Z):
    # Z = (c,m)
    n=Z.shape[1]
    A = np.zeros_like(Z, dtype=float)
    total=0
    Z=Z-np.max(Z,axis=0, keepdims=True)
    for i in range(n): 

        t=np.exp(Z[:,i:i+1])
        total=np.sum(t)
        A[:,i:i+1]=t/total

    return A # A = (c,m)

def softmax_no_max_minus(Z):
    # Z = (c,m)
    n=Z.shape[1]
    A = np.zeros_like(Z, dtype=float)
    total=0

    for i in range(n): 

        t=np.exp(Z[:,i:i+1])
        total=np.sum(t)
        A[:,i:i+1]=t/total

    return A# A = (c,m)

def compute_cost_cross(ZL,Y):
    #ZL= (n^L,m)  Y= (c,m)
    ZL=ZL-np.max(ZL,axis=0, keepdims=True)
    t=np.exp(ZL)
    sum_t=np.sum(t,axis=0,keepdims=True)
    log_sum_t=np.log(sum_t)
    yk_zk=Y*ZL
    yk_zk_sum=np.sum(yk_zk,axis=0,keepdims=True)
    
    L=log_sum_t-yk_zk_sum
    J=np.mean(L)
    return J # J= ()

    

#모델 역전파 
def L_model_backward_muticlass(ZL, Y, caches):
     #ZL= (n^L,m)  Y= (c,m)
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
    #	X=(n^[0],m)
    _, ZL, _ = L_model_forward(X, parameters)

    prediction = np.argmax(ZL, axis=0)

    return prediction # (m,)

def mini_batch_muticlass_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,parameters=None,time_limit=None):
    #X=(n^[0],m) Y = (c,m)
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
    history["initial_train_cost"] = compute_cost_cross(ZL_initial, Y)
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
            mini_batch_cost = compute_cost_cross(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            if update_count <200:
                history["mini_batch_cost_list"].append(mini_batch_cost)

            parameters=update_parameters(parameters,grads,learning_rate)

            update_count+=1

        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost_cross(ZL, Y_test)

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

        if method == 'zero':
            parameters[f"W{l}"] = np.zeros((layer_dims[l], layer_dims[l-1]))
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

        if method == "randn10":
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 10
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

        if method == "randn001":
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 0.01
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

    return parameters # 

def debug_muticlass_gradient_checks_test(X,Y):
    #초기 파라미터 설정
    layer_dims = [64, 8, 10]
    L=len(layer_dims)
    parameters={}
    rng = np.random.default_rng(0)

    indices = rng.random.permutation(X.shape[1])[:20]
    X_shuffled = X[:, indices]
    Y_shuffled = Y[:, indices]

    np.random.seed(0)
    for l in range(1,L):
        
        parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
        parameters[f"b{l}"] = rng.normal(size=(layer_dims[l], 1)) * 0.1
    
    #기울기 계산 
    np.random.seed(0)
    AL,ZL,caches=L_model_forward(X_shuffled,parameters)
    np.random.seed(0)
    grads=L_model_backward_muticlass(ZL,Y_shuffled,caches)
    analytic_grad = flatten_grads(grads)

    #theta용 비용함수
    def theta_cost_function(theta):
        restored_parameters = {}
        start = 0

        for l in range(1, L):
            for key in (f"W{l}", f"b{l}"):
                size = parameters[key].size
                shape = parameters[key].shape

                restored_parameters[key] = theta[start:start + size].reshape(shape)
                start += size
        
        np.random.seed(0)
        _, ZL, _ = L_model_forward(X_shuffled, restored_parameters)
        return compute_cost_cross(ZL, Y_shuffled)
    
    #실제 기울기 검증 
    theta=flatten_parame(parameters)
    error=grad_check(theta_cost_function,theta,analytic_grad,epsilon=1e-5)

    return error

def full_muticlass_L_layer_model(X, Y, layer_dims, num_iterations, learning_rate, X_test, Y_test,parameters=None):
    #X=(n^[0],m) Y = (c,m)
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
    history["initial_train_cost"] = compute_cost_cross(ZL_initial, Y)

    for i in range(num_iterations):
        AL,ZL,caches=L_model_forward(X, parameters)
        grads=L_model_backward_muticlass(ZL, Y, caches)
        parameters=update_parameters(parameters,grads,learning_rate)


        #비용 계산 
        AL,ZL,caches_cost_train=L_model_forward(X, parameters)
        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)

        append_cost_function=compute_cost_cross(caches_cost_train[f"{L-1}"]["Z"], Y)
        test_cost_function=compute_cost_cross(caches_cost_test[f"{L-1}"]["Z"], Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(
            test_cost_function
        )

        if((i+1)%1==0):
            predict_train = predict_muti_class(parameters, X)
            predict_test = predict_muti_class(parameters, X_test)

            history["accuracy_iterations"].append(i + 1)
            history["train_accuracy"].append(
                np.mean(predict_train == np.argmax(Y, axis=0))
            )

            history["test_accuracy"].append(
                np.mean(predict_test == np.argmax(Y_test, axis=0))
            )
    return parameters, history




def history_to_softmax_prob(parameters,result,X_test,title=None):

    W = parameters["W1"]
    b_soft = parameters["b1"]

    w = result["w"]
    b_logi= result["b"]

    w_flatten=result["w"].flatten()
    b_flatten=result["b"].flatten()

    W_diff = W[1] - W[0]
    b_diff = b_soft[1] - b_soft[0]

    abs_w=np.abs(W_diff-w_flatten)
    max_W=np.max(abs_w)
    abs_b=np.abs(b_diff-b_flatten)
    max_b=np.max(abs_b)


    Z_logi = w.T @ X_test + b_logi
    A_logi= sigmoid(Z_logi)

    _, ZL, _ = L_model_forward(X_test, parameters)
    A_soft = softmax(ZL)

    abs_prob =np.abs( A_soft[1, :] - A_logi[0, :])
    max_prob=np.max(
       abs_prob
    )

    if title == None:
        print("W[1]과 W[0]의 차이: ", max_W)
        print("b[1]과 b[0]의 차이: ",max_b)
        print("시험 데이터 클래스 1 확률 차이: ",max_prob)
        print("\n")


    if title != None:
        print(title,"W[1]과 W[0]의 차이: ",max_W)
        print(title,"b[1]과 b[0]의 차이: ",max_b)
        print(title,"시험 데이터 클래스 1 확률 차이: ",max_prob)
        print("\n")

    return ""

def history_to_softmax_table(history,title):

    print(title,"0회 시점 비용: " , history["initial_train_cost"])
    print(title,"최종 시점 비용: " , history["cost_list"][-1])
    print(title,"학습 정확도: " , history["train_accuracy"][-1])
    print(title,"dev 정확도: " , history["test_accuracy"][-1])
    print("\n\n")
    return ""


def cost_function_plot(history,title):

    horizontal = np.arange(1, len(history["cost_list"]) + 1)
    plt.plot(horizontal, history["cost_list"], label=f"{title} train")
    plt.plot(horizontal, history["test_cost_list"], label=f"{title} test")

    plt.title(f"cost_function")
    plt.xlabel("num_iterations")
    plt.ylabel("cost")
    plt.yscale("log")
    plt.legend()

#batch-norm

def initialize_parameters_deep_batch_norm(layer_dims,seed=None,method="He"):
    parameters = {}

    if (seed != None):
        np.random.seed(seed)
    else:
        np.random.seed(3)
    L=len(layer_dims)
    for l in range(1,L):

        if method == 'He':

            if l == L-1:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
                parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
            else:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
                parameters[f"beta{l}"] = np.zeros((layer_dims[l], 1))
                parameters[f"gamma{l}"] = np.zeros((layer_dims[l], 1))+1
                

        if method == 'randn001':
            if l == L-1:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 0.01
                parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
            else:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 0.01
                parameters[f"beta{l}"] = np.zeros((layer_dims[l], 1))
                parameters[f"gamma{l}"] = np.zeros((layer_dims[l], 1))+1


        if method == 'randn10':
            if l == L-1:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 10
                parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
            else:
                parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 10
                parameters[f"beta{l}"] = np.zeros((layer_dims[l], 1))
                parameters[f"gamma{l}"] = np.zeros((layer_dims[l], 1))+1

    return parameters # 

def linear_forward_batch_norm(A_prev, W,gamma,beta,mean_run=None,var_run=None,b=None):
    # A_prev = (n^l-1,m) W = (n^l,n^l-1) b = (n^l,1) 
    cache={}
    if b is None:
        Z = W @ A_prev 
    else:
        Z= W@ A_prev +b
        cache["b"]=b

    if mean_run is None:
        mean = Z.mean(axis=1, keepdims=True)
        var = Z.var(axis=1, keepdims=True)
    else:
        mean = mean_run
        var = var_run  
        
    Z_norm=(Z-mean)/ np.sqrt(var+1e-5)
    Z_til=gamma*Z_norm+beta

    cache["W"] = W 
    cache["gamma"] = gamma
    cache["beta"] = beta
    cache["Z"] = Z 
    cache["Z_norm"] = Z_norm 
    cache["Z_til"] = Z_til 
    cache["var"]=var
    cache["mean"]=mean
    cache["A_prev"]=A_prev

    return Z_til,cache # Z = (n^l,m)
    
def linear_activation_forward_batch_norm(A_prev, W, gamma,beta, activation,mean_run=None,var_run=None,b=None):
    # A_prev=(n^[l-1],m), W=(n^[l],n^[l-1]) gamma=(n^[l],1), beta=(n^[l],1)s
    Z,cache = linear_forward_batch_norm(A_prev, W, gamma,beta,mean_run,var_run,b)
    A = activation(Z)

    cache["A"]=A
    cache["activation"]=activation

    return A,cache    #  A= (n^l,m) 

#순전파
def L_model_forward_batch_norm(X, parameters,mean_run=None,var_run=None,b_test=None):
    # X = (n^[0],m)
    caches={}
    A_prev=X
    L = sum(key.startswith("W") for key in parameters)
    for l in range(1,L+1):

        if mean_run != None:
            if (l==L):
                A,cache=linear_activation_forward(A_prev,parameters[f"W{l}"],parameters[f"b{l}"],softmax)
                AL=A
                ZL=cache["Z"]
            else:
                A,cache= linear_activation_forward_batch_norm(A_prev,parameters[f"W{l}"],parameters[f"gamma{l}"],parameters[f"beta{l}"],relu,mean_run[f"{l}"],var_run[f"{l}"])

        else:
            if (l==L):
                A,cache=linear_activation_forward(A_prev,parameters[f"W{l}"],parameters[f"b{l}"],softmax) 
                AL=A
                ZL=cache["Z"]
            else:
                A,cache= linear_activation_forward_batch_norm(A_prev,parameters[f"W{l}"],parameters[f"gamma{l}"],parameters[f"beta{l}"],relu)

        if b_test != None:
            if (l==L):
                A,cache=linear_activation_forward(A_prev,parameters[f"W{l}"],parameters[f"b{l}"],softmax) 
                AL=A
                ZL=cache["Z"]
            else:
                A,cache= linear_activation_forward_batch_norm(A_prev,parameters[f"W{l}"],parameters[f"gamma{l}"],parameters[f"beta{l}"],relu,b=b_test[f"b{l}"])
 
        A_prev=A
        caches[f"{l}"]=cache


    return AL,ZL,caches #AL= (n^L,m)  ZL= (n^L,m) 

# 역전파 파라미터
def linear_backward_batch_norm(dZ_tilde, cache,epsilon,b_test=None):
    #dZ= (n^[l],m)
    dbeta=np.sum(dZ_tilde,axis=1,keepdims=True)/dZ_tilde.shape[1]
    dgamma=np.sum(dZ_tilde*cache["Z_norm"],axis=1,keepdims=True)/dZ_tilde.shape[1]

    dZ_norm=cache["gamma"]*dZ_tilde
    dZ=(cache["gamma"]/np.sqrt(cache["var"]+epsilon)) *(dZ_tilde-dbeta -cache["Z_norm"] *dgamma)

    dW= (dZ @ cache["A_prev"].T) /dZ.shape[1]
    dA_prev= cache["W"].T @dZ

    if b_test != None:
        db = np.sum(dZ,axis=1 ,keepdims= True)/dZ.shape[1]
        return dA_prev,dW,dbeta,dgamma ,db # dA_prev=(n^[l-1],m) dW=(n^[l],n^[l-1]) dbeta=(n^[l],1), dgamma=(n^[l],1) db=(n^[l],1) 
    return dA_prev,dW,dbeta,dgamma# dA_prev=(n^[l-1],m) dW=(n^[l],n^[l-1]) dbeta=(n^[l],1), dgamma=(n^[l],1) 
# 역전파 dz 계산
def linear_activation_backward_batch_norm(dA, cache, activation,b_test=None):
        #dZ= (n^[l],m)
    if (activation == relu):
        dZ = dA * (cache["Z_til"] > 0)

    if b_test==None:
        dA_prev,dW,dbeta,dgamma =linear_backward_batch_norm(dZ, cache,1e-5)
    else:
        dA_prev,dW,dbeta,dgamma,db =linear_backward_batch_norm(dZ, cache,1e-5,b_test=b_test)
        return dA_prev,dW,dbeta,dgamma,db # dA_prev=(n^[l-1],m) dW=(n^[l],n^[l-1]) dbeta=(n^[l],1), dgamma=(n^[l],1) db=(n^[l],1) 
    return dA_prev,dW,dbeta,dgamma # dA_prev=(n^[l-1],m) dW=(n^[l],n^[l-1]) dbeta=(n^[l],1), dgamma=(n^[l],1) 
        
#모델 역전파 

def L_model_backward_batch_norm(ZL, Y, caches,b_test=None):
     #ZL= (n^L,m)  Y= (c,m)
    grads={}
    L= len(caches)

    AL=softmax(ZL)

    dZ = AL - Y
    dA_prev, dW, db = linear_backward(dZ, caches[f"{L}"])

    grads[f"dA{L-1}"] = dA_prev
    grads[f"dW{L}"] = dW
    grads[f"db{L}"] = db
    

    for i in range(L-1, 0, -1):
        if b_test==None:
            cache=caches[f"{i}"]
            activation=cache["activation"]
            dA_prev,dW,dbeta,dgamma=linear_activation_backward_batch_norm(dA_prev,cache,activation)
            grads[f"dA{i-1}"] = dA_prev
            grads[f"dW{i}"] = dW
            grads[f"dbeta{i}"] = dbeta
            grads[f"dgamma{i}"] = dgamma    
        else:
            cache=caches[f"{i}"]
            activation=cache["activation"]
            dA_prev,dW,dbeta,dgamma,db=linear_activation_backward_batch_norm(dA_prev,cache,activation,b_test=b_test)
            grads[f"dA{i-1}"] = dA_prev
            grads[f"dW{i}"] = dW
            grads[f"dbeta{i}"] = dbeta
            grads[f"dgamma{i}"] = dgamma
            grads[f"db{i}"] = db

    return grads #dW=(n^[l],n^[l-1]) db=(n^[l],1)

def update_parameters_batch_norm(parameters, grads, learning_rate):
    L = sum(key.startswith("W") for key in parameters)
    
    for i in range (1,L+1):
        if i==L:
            parameters[f"W{i}"]=  parameters[f"W{i}"] - learning_rate * grads[f"dW{i}"]
            parameters[f"b{i}"]=  parameters[f"b{i}"] - learning_rate * grads[f"db{i}"]
        else:
            parameters[f"W{i}"]=  parameters[f"W{i}"] - learning_rate * grads[f"dW{i}"]
            parameters[f"beta{i}"]=  parameters[f"beta{i}"] - learning_rate * grads[f"dbeta{i}"]
            parameters[f"gamma{i}"]=  parameters[f"gamma{i}"] - learning_rate * grads[f"dgamma{i}"]
        
    return parameters #W=(n^[l],n^[l-1]) db=(n^[l],1)

def predict_muti_class_batch_norm(parameters, X,mean_run,var_run):
    #X=(n^[0],m)
    _, ZL, _ = L_model_forward_batch_norm(X, parameters,mean_run,var_run)

    prediction = np.argmax(ZL, axis=0)

    return prediction # (m,)

#전체 모델 
def mini_batch_L_layer_model_batch_norm(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,parameters=None,time_limit=None):
    #X=(n^[0],m) Y = (c ,m)
    L=len(layer_dims)
    if parameters is None:
        parameters = initialize_parameters_deep_batch_norm(layer_dims)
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

    _, ZL_initial, _ = L_model_forward_batch_norm(X, parameters)
    history["initial_train_cost"] = compute_cost_cross(ZL_initial, Y)
    epoch=0
    epoch_t_list=[]
    update_count=0

    y = np.argmax(Y, axis=0)
    y_test = np.argmax(Y_test, axis=0)
    mean_run = {}
    var_run = {}

    for l in range(1, len(layer_dims)):
        mean_run[f"{l}"] = np.zeros((layer_dims[l], 1))
        var_run[f"{l}"] = np.ones((layer_dims[l], 1))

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

            AL,ZL,caches=L_model_forward_batch_norm(X_mini[i], parameters)

            grads=L_model_backward_batch_norm(ZL, Y_mini[i], caches)

            mini_batch_cost = compute_cost_cross(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            if update_count <200:
                history["mini_batch_cost_list"].append(mini_batch_cost)

            for l in range(1, len(caches)):

                mean_run[f"{l}"] = weighted_average(
                    caches[f"{l}"]["mean"], 0.9, mean_run[f"{l}"]
                )

                var_run[f"{l}"] = weighted_average(
                    caches[f"{l}"]["var"], 0.9, var_run[f"{l}"]
                )

            parameters=update_parameters_batch_norm(parameters,grads,learning_rate)

            update_count+=1

        
        #비용 계산 
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward_batch_norm(X_test, parameters,mean_run,var_run)
        test_cost_function=compute_cost_cross(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict_muti_class_batch_norm(parameters, X,mean_run,var_run)
        predict_test = predict_muti_class_batch_norm(parameters, X_test,mean_run,var_run)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == y))
        history["test_accuracy"].append(np.mean(predict_test == y_test))
        end = time.time()
        history["epoch_time"].append(end-total_start)
        history["update_count"]=update_count

    total_end=time.time()
    history["total_time"] = time.time() - total_start
    history["total_epoch"] = len(history["cost_list"])

    print("학습 걸린 시간: " + str((total_end-total_start))+" s")
    print("총 업데이트 횟수: ",update_count)
    return parameters, history


def count_parameters(parameters,title):

    W_count = 0
    b_count = 0
    gamma_count = 0
    beta_count = 0
    total_count={}

    for key, value in parameters.items():

        if key.startswith("W"):
            W_count += value.size

        elif key.startswith("gamma"):
            gamma_count += value.size

        elif key.startswith("beta"):
            beta_count += value.size

        elif key.startswith("b"):
            b_count += value.size

    total = W_count + b_count + gamma_count + beta_count

    print(title,"W 개수:", W_count)
    print(title,"b 개수:", b_count)
    print(title,"gamma 개수:", gamma_count)
    print(title,"beta 개수:", beta_count)
    print(title,"전체 파라미터 수:", total)
    
    return ""


def flatten_grads_batch(grads):
    L = sum(key.startswith("dW") for key in grads)
    parts = []

    for i in range(1, L+1 ):
        if i==L:
            dW_reshape = np.asarray(grads[f"dW{i}"]).flatten()
            db_reshape = np.asarray(grads[f"db{i}"]).flatten()
            parts.append(dW_reshape)
            parts.append(db_reshape)


        else: 
            dW_reshape = np.asarray(grads[f"dW{i}"]).flatten()
            dgamma_reshape = np.asarray(grads[f"dgamma{i}"]).flatten()
            dbeta_reshape = np.asarray(grads[f"dbeta{i}"]).flatten()
            
            parts.append(dW_reshape)
            parts.append(dbeta_reshape)
            parts.append(dgamma_reshape)

    theta = np.concatenate(parts)
    return theta

def flatten_parame_batch_norm(parameters):
    L = sum(key.startswith("W") for key in parameters)
    parts = []

    for i in range(1, L + 1):

        if i==L:
            W_reshape = np.asarray(parameters[f"W{i}"]).flatten()
            b_reshape = np.asarray(parameters[f"b{i}"]).flatten()
            parts.append(W_reshape)
            parts.append(b_reshape)


        else: 
            W_reshape = np.asarray(parameters[f"W{i}"]).flatten()
            gamma_reshape = np.asarray(parameters[f"gamma{i}"]).flatten()
            beta_reshape = np.asarray(parameters[f"beta{i}"]).flatten()
            
            parts.append(W_reshape)
            parts.append(beta_reshape)
            parts.append(gamma_reshape)



    theta = np.concatenate(parts)
    return theta

def debug_batch_norm_gradient_checks_test(X,Y):
    #초기 파라미터 설정
    layer_dims = [64, 8, 6, 10]
    L=len(layer_dims)
    parameters={}
    rng = np.random.default_rng(0)

    indices = rng.random.permutation(X.shape[1])[:20]
    X_shuffled = X[:, indices]
    Y_shuffled = Y[:, indices]

    np.random.seed(0)
    for l in range(1,L):
        
        if l == L-1:
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
            parameters[f"b{l}"] = rng.normal(size=(layer_dims[l], 1)) * 0.1
        else:
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
            parameters[f"beta{l}"] = rng.normal(size=(layer_dims[l], 1)) * 0.1
            parameters[f"gamma{l}"] = rng.normal(size=(layer_dims[l], 1)) * 0.1 + 1
                
    #기울기 계산 
    np.random.seed(0)
    AL,ZL,caches=L_model_forward_batch_norm(X_shuffled,parameters)
    np.random.seed(0)
    grads=L_model_backward_batch_norm(ZL,Y_shuffled,caches)
    analytic_grad = flatten_grads_batch(grads)

    #theta용 비용함수
    def theta_cost_function(theta):
        restored_parameters = {}
        start = 0

    
        for l in range(1, L):
            if l == L-1:
                keys = (f"W{l}", f"b{l}")
            else:
                keys = (f"W{l}", f"beta{l}", f"gamma{l}")
            
            for key in keys:
                size = parameters[key].size
                shape = parameters[key].shape

                restored_parameters[key] = theta[start:start + size].reshape(shape)
                start += size    
        
        np.random.seed(0)
        _, ZL, _ = L_model_forward_batch_norm(X_shuffled, restored_parameters)
        return compute_cost_cross(ZL, Y_shuffled)
    
    #실제 기울기 검증 
    theta=flatten_parame_batch_norm(parameters)
    error=grad_check(theta_cost_function,theta,analytic_grad,epsilon=1e-5)

    return error

def initialize_b_batch_norm(layer_dims):
    np.random.seed(3)
    b_test = {}

    L = len(layer_dims)

    for l in range(1, L-1):
        b_test[f"b{l}"] = np.zeros((layer_dims[l], 1))

    return b_test

def history_to_batch_norm_table(history,title):

    print(title,"0회 시점 비용: " , history["initial_train_cost"])
    print(title,"10 epoch 시점 비용: " , history["cost_list"][9])
    print(title,"최종 시점 비용: " , history["cost_list"][-1])
    print(title,"학습 정확도: " , history["train_accuracy"][-1])
    print(title,"dev 정확도: " , history["test_accuracy"][-1])
    print("\n\n")

    return ""

def history_to_batch_norm_table_lr(history,title):

    print(title,"10 epoch 시점 비용: " , history["cost_list"][9])
    print(title,"최종 시점 비용: " , history["cost_list"][-1])
    print(title,"학습 정확도: " , history["train_accuracy"][-1])
    print(title,"dev 정확도: " , history["test_accuracy"][-1])
    print("\n\n")

    return ""

def evaluate_batch_norm(X, Y, parameters, batch_size):

    m = X.shape[1]
    correct = 0
    predictions=[]

    for i in range(0, m, batch_size):

        X_batch = X[:, i:i+batch_size]
        Y_batch = Y[:, i:i+batch_size]

        AL, ZL, caches = L_model_forward_batch_norm(
            X_batch, parameters
        )

        prediction = np.argmax(ZL, axis=0)
        y = np.argmax(Y_batch, axis=0)

        predictions.append(prediction)

        correct += np.sum(prediction == y)
    
    predictions = np.concatenate(predictions)  

    if batch_size == 1:
        print("예측 결과:", predictions[:3])
        print("실제 결과:", np.argmax(Y, axis=0)[:3])
        print("클래스별 예측 개수:", np.bincount(predictions, minlength=10))
        print("예측한 클래스 종류:", np.unique(predictions))

    return correct / m



#하이퍼 파라미터 탐색

from optimization import v_init, update_adam_parameters

def mini_batch_multi_adam_L_layer_model(X, Y, layer_dims, epoch_num_iterations, learning_rate, X_test, Y_test,mini_batch_size,beta,beta_2,epsilon,parameters=None):
    # X=(n^[0],m) Y = (C,m)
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
    history["initial_train_cost"] = compute_cost_cross(ZL_initial, Y)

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
            grads=L_model_backward_muticlass(ZL, Y_mini[i], caches)
            update_count+=1

            mini_batch_cost = compute_cost_cross(ZL, Y_mini[i])
            epoch_loss_sum += mini_batch_cost * X_mini[i].shape[1]

            parameters,v_list,s_list=update_adam_parameters(
                parameters,grads,learning_rate,
                beta,beta_2,epsilon,
                v_list,s_list,update_count
            )


        #비용 계산
        append_cost_function = epoch_loss_sum / X.shape[1]

        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)
        test_cost_function=compute_cost_cross(ZL, Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(test_cost_function)


        predict_train = predict_muti_class(parameters, X)
        predict_test = predict_muti_class(parameters, X_test)

        history["accuracy_iterations"].append(epoch + 1)
        history["train_accuracy"].append(np.mean(predict_train == np.argmax(Y,axis=0)))
        history["test_accuracy"].append(np.mean(predict_test == np.argmax(Y_test,axis=0)))

    end = time.perf_counter()
    return parameters, history

def print_hi(bins,uniform_counts,log_counts):
    
    for i in range(len(bins)-1):  
     print(f'{bins[i]:.0e} ~ {bins[i+1]:.0e} : ',"균등= ", uniform_counts[i],"개" ,"로그: " ,log_counts[i] ,"개"  )

def hyperparameter_to_print(historys,title):
    lr_set = set()
    best_accuracy = 0
    dev_cut = 0


    for history in historys:

        lr = history["lr"]
        eps = history["eps"]
        dev_accuracy = history["test_accuracy"][-1]
        dev_cost = history["test_cost_list"][-1]

        lr_set.add(lr)

        if (dev_accuracy > best_accuracy or
            (dev_accuracy == best_accuracy and dev_cost < best_cost)):

            best_accuracy = dev_accuracy
            best_cost = dev_cost
            best_lr = lr
            best_eps = eps

        if dev_accuracy >= 0.97:
            dev_cut += 1

    print(title,"학습 횟수: ", len(historys))
    print(title,"서로 다른 α의 개수: ", len(lr_set))
    print(title,"최고 dev 정확도: ", best_accuracy)
    print(title,"그때의 α: ", best_lr)
    print(title,"그때의 ε: ", best_eps)
    print(title,"dev 정확도 97% 이상인 후보 수: ", dev_cut)
    print(title,"\n")

    return ""

def grid_accuracy_to_print(historys_grid):

    lr_list = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    for lr in lr_list:

        accs = []

        for history in historys_grid:

            if history["lr"] == lr:
                accs.append(history["test_accuracy"][-1])

        print(f"lr: {lr}  | 최솟값 ~ 최대값: {min(accs)} ~ {max(accs)}")

    return ""

def get_top5_history(historys):

    dev_accuracy = []
    dev_cost = []

    for history in historys:

        dev_accuracy.append(history["test_accuracy"][-1])
        dev_cost.append(history["test_cost_list"][-1])

    indices = np.lexsort((dev_cost, -np.array(dev_accuracy)))[:5]

    top5 = []

    for i in indices:
        top5.append(historys[i])

    return top5

def plot_hyperparameter(historys_grid, historys_rand):

    grid_lr = [h["lr"] for h in historys_grid]
    grid_acc = [h["test_accuracy"][-1] for h in historys_grid]

    rand_lr = [h["lr"] for h in historys_rand]
    rand_acc = [h["test_accuracy"][-1] for h in historys_rand]

    plt.figure(figsize=(10, 6))

    plt.scatter(grid_lr, grid_acc,
                color="blue", marker="o", label="Grid", alpha=0.6)

    plt.scatter(rand_lr, rand_acc,
                color="red", marker="x", label="Random", alpha=0.8)

    plt.xscale("log")

    plt.xlabel("Learning Rate (α)")
    plt.ylabel("Dev Accuracy")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_hyperparameter_fine(historys_grid, historys_rand,historys_find):

    grid_lr = [h["lr"] for h in historys_grid]
    grid_acc = [h["test_accuracy"][-1] for h in historys_grid]

    rand_lr = [h["lr"] for h in historys_rand]
    rand_acc = [h["test_accuracy"][-1] for h in historys_rand]

    find_lr = [h["lr"] for h in historys_find]
    find_acc = [h["test_accuracy"][-1] for h in historys_find]    

    plt.figure(figsize=(10, 6))

    plt.scatter(grid_lr, grid_acc,
                color="blue", marker="o", label="Grid", alpha=0.6)

    plt.scatter(rand_lr, rand_acc,
                color="red", marker="x", label="Random", alpha=0.8)

    plt.scatter(find_lr, find_acc,
                color="yellow", marker="x", label="find", alpha=0.8)


    plt.xscale("log")

    plt.xlabel("Learning Rate (α)")
    plt.ylabel("Dev Accuracy")

    plt.legend()
    plt.grid(True, alpha=0.3)


def main():
    digits = load_digits()
    X, y = digits.data, digits.target                    # (1797, 64), (1797,)

    X_rest, X_te, y_rest, y_te = train_test_split(
        X, y, test_size=360, random_state=0, stratify=y)
    X_tr, X_dv, y_tr, y_dv = train_test_split(
        X_rest, y_rest, test_size=360, random_state=0, stratify=y_rest)

    train_X, dev_X, test_X = X_tr.T / 16.0, X_dv.T / 16.0, X_te.T / 16.0  # (64, 1077), (64, 360), (64, 360)
    train_y, dev_y, test_y = y_tr.reshape(1, -1), y_dv.reshape(1, -1), y_te.reshape(1, -1)

    print("원 핫 코드 검증: ",one_hot(np.array([[0, 2, 1]]), 3))

    train_y=one_hot(train_y,10)
    dev_y=one_hot(dev_y,10)
    test_y=one_hot(test_y,10)


    print("test 데이터셋 shape: ",train_y.shape)

    def experiment_softmax_valid():

        Z=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
        A=softmax(Z)
        print("소프트맥스 함수 검증: ",np.sum(A,axis=0))
        
        Z_no=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
        A_no=softmax_no_max_minus(Z_no)
        print("소프트맥스 함수 검증(최대값 차감 x): ",np.sum(A_no,axis=0))

        layer_dims = [64, 10]

        parameters_zero=initialize_parameters_deep(layer_dims,method="zero")

        parameters,history=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,1000,0.01,dev_X,dev_y,300,parameters=parameters_zero)

        print("초기 비용: ", history["initial_train_cost"])

        error=debug_muticlass_gradient_checks_test(train_X,train_y)

        print("다중 클래스 기울기 검증 상대 오차: ", error)
        
        #환원 검증
        digits = load_digits()
        mask = (digits.target == 0) | (digits.target == 1)
        X, y = digits.data[mask], digits.target[mask]        # (360, 64), (360,)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=0, stratify=y)

        X_train = X_tr.T / 16.0        # (64, 288)
        X_test  = X_te.T / 16.0        # (64, 72)
        Y_train = y_tr.reshape(1, -1)  # (1, 288)
        Y_test  = y_te.reshape(1, -1)  # (1, 72)


        result_rate_05 = model(X_train, Y_train, X_test, Y_test,learning_rate=0.5)
        result_rate_025 = model(X_train, Y_train, X_test, Y_test,learning_rate=0.25)
        
        Y_train_onehot = one_hot(Y_train, 2)
        Y_test_onehot = one_hot(Y_test, 2)

        layer_dims = [64, 2]

        parameters_zero=initialize_parameters_deep(layer_dims,method="zero")

        parameters_logi_rate_05,history_logi_rate_05=full_muticlass_L_layer_model(X_train,Y_train_onehot,layer_dims,2000,0.5,X_test,Y_test_onehot,parameters=parameters_zero)

        parameters_logi_rate_025,history_logi_rate_025=full_muticlass_L_layer_model(X_train,Y_train_onehot,layer_dims,2000,0.25,X_test,Y_test_onehot,parameters=parameters_zero)

        history_to_softmax_prob(parameters_logi_rate_05,result_rate_05,X_test,title='softmax 학습률 0.5: ')
        history_to_softmax_prob(parameters_logi_rate_025,result_rate_05,X_test,title='softmax 학습률 0.25: ')


        return ""

    def experiment_softmax_table():
        layer_dims=[64, 10]
        
        parameters_zero=initialize_parameters_deep(layer_dims,method="zero")

        parameters,history=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,200,0.1,dev_X,dev_y,64,parameters=parameters_zero)
        history_to_softmax_table(history,"[64,10] 초기화=0: ")
        cost_function_plot(history, 'layer_dims=[64,10]')


        layer_dims=[64, 32,10]

        parameters,history=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,200,0.1,dev_X,dev_y,64)
        history_to_softmax_table(history,"[64,32 10] 초기화=1: ")
        cost_function_plot(history,'layer_dims=[64,32,10]')
        plt.show()

    experiment_softmax_valid()
    experiment_softmax_table()

    def experiment_batch_normlization():

        layer_dims = [64, 32, 32, 32, 32, 10]

        parameters,history=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,1000,0.01,dev_X,dev_y,300)

        error=debug_batch_norm_gradient_checks_test(train_X,train_y)

        print("배치 정규화 기울기 상대 오차: ", error)

        layer_dims = [64, 32, 32, 32, 32, 10]

        # 파라미터 초기화
        parameters = initialize_parameters_deep_batch_norm(layer_dims)
        b_test = initialize_b_batch_norm(layer_dims)

        # 순전파
        AL, ZL, caches = L_model_forward_batch_norm(
            train_X, parameters, b_test=b_test
        )

        # 역전파
        grads = L_model_backward_batch_norm(
            ZL, train_y, caches, b_test=b_test
        )

        # db 출력
        for l in range(1, len(layer_dims) - 1):
            max_abs_db = np.max(np.abs(grads[f"db{l}"]))
            print(f"{l}층 |db| 최댓값: {max_abs_db:.6e}")  


        # 크기 불변성 체크 
        
        layer_dims=[64, 32, 32, 10]
        parameters = initialize_parameters_deep_batch_norm(layer_dims)

        AL, ZL, caches = L_model_forward_batch_norm(train_X, parameters)
        grads = L_model_backward_batch_norm(ZL, train_y, caches)

        cost_before = compute_cost_cross(ZL, train_y)
        dW1_before = np.linalg.norm(grads["dW1"])                                
        dW2_before = np.linalg.norm(grads["dW2"])
        dW3_before = np.linalg.norm(grads["dW3"])

        parameters_w1_10= parameters.copy()
        parameters_w1_10["W1"] = parameters["W1"]*10

        AL_w1_10, ZL_w1_10, caches_w1_10 = L_model_forward_batch_norm(
            train_X, parameters_w1_10)
        cost_w1_10=compute_cost_cross(ZL_w1_10,train_y)

        grads_w1_10 = L_model_backward_batch_norm(
            ZL_w1_10, train_y, caches_w1_10)
        dW1_after = np.linalg.norm(grads_w1_10["dW1"])

        print("W1 비용 적용 전과 후 차이: ",cost_w1_10-cost_before)
        print("dW1 크기 적용 전과 후 차이: ",dW1_after-dW1_before)

        parameters_w2_10= parameters.copy()
        parameters_w2_10["W2"] = parameters["W2"]*10

        AL_w2_10, ZL_w2_10, caches_w2_10 = L_model_forward_batch_norm(
            train_X, parameters_w2_10)

        cost_w2_10=compute_cost_cross(ZL_w2_10,train_y)

        grads_w2_10 = L_model_backward_batch_norm(
            ZL_w2_10, train_y, caches_w2_10)
        dW2_after = np.linalg.norm(grads_w2_10["dW2"])

        print("W2 비용 적용 전과 후 차이: ",cost_w2_10-cost_before)
        print("dW2 크기 적용 전과 후 차이: ",dW2_after-dW2_before)

        parameters_w3_10= parameters.copy()
        parameters_w3_10["W3"] = parameters["W3"]*10

        AL_w3_10, ZL_w3_10, caches_w3_10 = L_model_forward_batch_norm(
            train_X, parameters_w3_10)
        cost_w3_10=compute_cost_cross(ZL_w3_10,train_y)

        grads_w3_10 = L_model_backward_batch_norm(
            ZL_w3_10, train_y, caches_w3_10)
        dW3_after = np.linalg.norm(grads_w3_10["dW3"])

        print("W3 비용 적용 전과 후 차이: ",cost_w3_10-cost_before)
        print("dW3 크기 적용 전과 후 차이: ",dW3_after-dW3_before)


    def experiment_batch_normlization_table():
        layer_dims = [64, 32, 32, 32, 32, 10]
        
        #파라미터 생성
        parameters_randn_001=initialize_parameters_deep(layer_dims,method="randn001")
        parameters_randn_001_bn=initialize_parameters_deep_batch_norm(layer_dims,method="randn001")

        #실제 학습
        trained_parameter_randn_001,history_randn_001=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64,parameters=parameters_randn_001)
        trained_parameters_randn_001_bn,history_randn_001_bn=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64,parameters=parameters_randn_001_bn)

        history_to_batch_norm_table(history_randn_001,"bn 없음 randn*0.01: ")
        history_to_batch_norm_table(history_randn_001_bn,"bn 있음 randn*0.01: ")

        train_cost_function_plot(history_randn_001,title='bn x randn*0.01')
        train_cost_function_plot(history_randn_001_bn,title='bn o randn*0.01')

        #He 학습
        parameters_He,history_He=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64)
        parameters_He_bn,history_He_bn=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64)

        history_to_batch_norm_table(history_He,"bn 없음 He: ")
        history_to_batch_norm_table(history_He_bn,"bn 있음 He: ")

        train_cost_function_plot(history_He,title='bn x He')
        train_cost_function_plot(history_He_bn,title='bn o He')

        #파라미터 생성
        parameters_randn_10=initialize_parameters_deep(layer_dims,method="randn10")
        parameters_randn_10_bn=initialize_parameters_deep_batch_norm(layer_dims,method="randn10")

        #randn * 10 학습
        parameters,history_randn_10=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64,parameters=parameters_randn_10)
        parameters,history_randn_10_bn=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,100,0.1,dev_X,dev_y,64,parameters=parameters_randn_10_bn)

        history_to_batch_norm_table(history_randn_10,"bn 없음 randn*10: ")
        history_to_batch_norm_table(history_randn_10_bn,"bn 있음 randn*10: ")

        train_cost_function_plot(history_randn_10_bn,title='bn o randn*10')
        plt.legend()
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()


        #학습률 테이블 생성
        parameters,history_lr_001=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,100,0.01,dev_X,dev_y,64)
        parameters_lr_1,history_lr_1=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,100,1,dev_X,dev_y,64)
        
        history_to_batch_norm_table_lr(history_lr_001,"bn 없음 학습률=0.01: ")
        history_to_batch_norm_table_lr(history_lr_1,"bn 없음 학습률=1: ")


        parameters,history_lr_001_bn=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,100,0.01,dev_X,dev_y,64)
        parameters,history_lr_1_bn=mini_batch_L_layer_model_batch_norm(train_X,train_y,layer_dims,100,1,dev_X,dev_y,64)

        history_to_batch_norm_table_lr(history_lr_001_bn,"bn 있음 학습률=0.01: ")
        history_to_batch_norm_table_lr(history_lr_1_bn,"bn 있음 학습률=1: ")

        train_cost_function_plot(history_lr_001,title='lr=0.01')
        train_cost_function_plot(history_He,title='lr=0.1')
        train_cost_function_plot(history_lr_1,title='lr=1')
        plt.legend()
        plt.title("gradient desent learning rate")
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()

        train_cost_function_plot(history_lr_001_bn,title='lr=0.01')
        train_cost_function_plot(history_He_bn,title='lr=0.1')
        train_cost_function_plot(history_lr_1_bn,title='lr=1')
        plt.legend()
        plt.title("batch normalization learning rate")
        plt.xlabel("num_iterations")
        plt.ylabel("cost")
        plt.yscale("log")
        plt.show()

        print("이동 평균 업데이트 횟수: ", history_He_bn["update_count"])


        dev_accuracy_360=evaluate_batch_norm(dev_X,dev_y,parameters_He_bn,360)
        print("dev 360개를 한 묶음으로 넣어 구한 통계 dev 정확도:" ,dev_accuracy_360)

        dev_accuracy_4=evaluate_batch_norm(dev_X,dev_y,parameters_He_bn,4)
        print("dev 4개를 한 묶음으로 넣어 구한 통계 dev 정확도:" ,dev_accuracy_4)

        dev_accuracy_1=evaluate_batch_norm(dev_X,dev_y,parameters_He_bn,1)
        print("dev 1개를 넣어 구한 통계 dev 정확도:" ,dev_accuracy_1)


        AL, ZL, caches_randn_001 = L_model_forward(dev_X,trained_parameter_randn_001 )

        L = len(caches_randn_001)

        A_last_randn_001 = caches_randn_001[f"{L-1}"]["A"]

        AL, ZL, caches_lr_001 = L_model_forward(dev_X, parameters_lr_1)

        L = len(caches_lr_001)

        count_parameters(parameters_He,"배치정규화를 쓰지 않은 신경망 파라미터 갯수: ")
        count_parameters(parameters_He_bn,"배치정규화를 쓴 신경망 파라미터 갯수: ")



        A_last_lr_001 = caches_lr_001[f"{L-1}"]["A"]
        print("randn*0.01 마지막 은닉층(A^[L-1]) 출력: ", A_last_randn_001[:, 0])
        print("lr=1 마지막 은닉층(A^[L-1]) 출력(샘플 1): ", A_last_lr_001[:, 0])
        print("lr=1 마지막 은닉층(A^[L-1]) 출력(샘플 2): ", A_last_lr_001[:, 1])
        print("lr=1 마지막 은닉층(A^[L-1]) 출력(샘플 3): ", A_last_lr_001[:, 2])

    experiment_batch_normlization()
    experiment_batch_normlization_table()

    def experiment_hyperparameter():
        layer_dims = [64, 32, 10]

        rng = np.random.default_rng(0)
        uniform_lr = rng.uniform(1e-4, 1, 1000)        # 균등
        log_lr     = 10 ** rng.uniform(-4, 0, 1000)    # 로그 척도

        bins = [1e-4, 1e-3, 1e-2, 1e-1, 1]

        uniform_counts, _ = np.histogram(uniform_lr, bins=bins)
        log_counts, _ = np.histogram(log_lr, bins=bins)

        print_hi(bins, uniform_counts,log_counts)

        # grid: α 5개 × ε 5개
        grid = [(10.0 ** a, 10.0 ** e) for a in (-4, -3, -2, -1, 0) for e in (-8, -7, -6, -5, -4)]

        # random: 로그 척도로 25개
        rng = np.random.default_rng(0)
        r_lr  = rng.uniform(-4, 0, 25)
        r_eps = rng.uniform(-8, -4, 25)
        rand = list(zip(10 ** r_lr, 10 ** r_eps))

        print(len(rand))
        historys_grid=[]
        historys_rand=[]


        for lr, eps in grid:

            _,history = mini_batch_multi_adam_L_layer_model(
                train_X, train_y, layer_dims,
                50, lr,
                dev_X, dev_y,
                64, 0.9, 0.999, eps
            )

            history["lr"] = lr
            history["eps"] = eps

            historys_grid.append(history)

        for lr, eps in rand:

            _,history = mini_batch_multi_adam_L_layer_model(
                train_X, train_y, layer_dims,
                50, lr,
                dev_X, dev_y,
                64, 0.9, 0.999, eps
            )

            
            history["lr"] = lr
            history["eps"] = eps

            historys_rand.append(history)
        
        hyperparameter_to_print(historys_grid,"grid: ")
        hyperparameter_to_print(historys_rand,"rand: ")

        plot_hyperparameter(historys_grid, historys_rand)
        plt.show()

        best_historys=get_top5_history(historys_rand) 

        grid_accuracy_to_print(historys_grid)

        lr_list = [history["lr"] for history in best_historys]
        lo =  np.min(lr_list)
        hi =  np.max(lr_list)

        print("lo: ",lo)
        print("hi: ",hi)

        rng = np.random.default_rng(1)
        r_lr  = rng.uniform(np.log10(lo), np.log10(hi), 10)
        r_eps = rng.uniform(-8, -4, 10)
        fine = list(zip(10 ** r_lr, 10 ** r_eps))

        historys_find=[]

        for lr, eps in fine:

            _,history = mini_batch_multi_adam_L_layer_model(
                train_X, train_y, layer_dims,
                50, lr,
                dev_X, dev_y,
                64, 0.9, 0.999, eps
            )

            
            history["lr"] = lr
            history["eps"] = eps

            historys_find.append(history)
        
        hyperparameter_to_print(historys_find,"find: ")
        plot_hyperparameter_fine(historys_grid, historys_rand,historys_find)
        plt.show()
        parameters,history = mini_batch_multi_adam_L_layer_model(train_X, train_y, layer_dims,50,0.014650244778091629,dev_X, dev_y,64, 0.9, 0.999,2.3834174836194105e-06)
        predict_test = predict_muti_class(parameters, test_X)
        test_accuracy=np.mean(predict_test == np.argmax(test_y, axis=0))

        print("최종 모델 학습 정확도: ", history["train_accuracy"][-1])
        print("최종 모델 dev 정확도: ", history["test_accuracy"][-1])
        print("최종 모델 test 정확도: ", test_accuracy)

        parameters,history = mini_batch_multi_adam_L_layer_model(train_X, train_y, layer_dims,50,0.005434095360850463,dev_X, dev_y,64, 0.9, 0.999,1.6322223380376209e-07)
        predict_test = predict_muti_class(parameters, test_X)
        test_accuracy=np.mean(predict_test == np.argmax(test_y, axis=0))

        print("fine 모델 test 정확도: ", test_accuracy)

    experiment_hyperparameter()



if __name__ == "__main__":
    main()