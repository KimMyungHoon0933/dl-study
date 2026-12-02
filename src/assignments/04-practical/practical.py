import numpy as np
np.random.seed(42)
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

from deep_nn import cost_function_plot,accuracy_plot,flatten_grads,flatten_parame

import numpy as np, sklearn.datasets


#가중치 초기화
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

        if method == "zero":
            parameters[f"W{l}"] = np.zeros((layer_dims[l], layer_dims[l-1])) 
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
        
        if method == "randn":
            parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * 10
            parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))


    return parameters # 

def history_to_print(history,title=None):

    if title == None:
        print("0회 훈련 비용: ", history["initial_train_cost"])
        print("최종 훈련 정확도: ", history["cost_list"][-1])
        print("최종 시험 정확도: ",history["test_cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("시험 정확도: ",history["test_accuracy"][-1])
        print("\n")


    if title != None:
        print(title, "0회 훈련 비용: ", history["initial_train_cost"])
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"최종 시험 비용: ",history["test_cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"시험 정확도: ",history["test_accuracy"][-1])
        print("\n")



#비용함수
def compute_cost(ZL,Y):
    #ZL= (n^L,m)  Y= (1,m)
    L = np.logaddexp(0, ZL) - Y * ZL
    J=np.sum(L)/ZL.shape[1]
    return J #(1,m)


#L2_비용함수
def L2_compute_cost(ZL,Y,parameters,lambd):
    #ZL= (n^L,m)  Y= (1,m)
    m=ZL.shape[1]
    L = np.logaddexp(0, ZL) - Y * ZL
    J_original=np.sum(L)/m

    squared_weights = 0.0

    for name, W in parameters.items():
        if name.startswith("W"):
            squared_weights += np.sum(W ** 2)
    J_regularization=  (lambd / (2*m)) * squared_weights
    J=J_original+ J_regularization

    return J #(1,m)


def L2_linear_backward(dZ, cache,W,lambd):
    #dZ= (n^[l],m)
    m=dZ.shape[1]
    dW_original= (dZ @ cache["A_prev"].T) /dZ.shape[1]
    dW=dW_original+ ((lambd / m) * W)
    db = np.sum(dZ,axis=1 ,keepdims= True)/dZ.shape[1]
    dA_prev= cache["W"].T @dZ
    return dA_prev,dW,db  #dA_prev= (n^[l],m) dW=(n^[l],n^[l-1]) db=(n^[l],1)

# 역전파 dz 계산
def L2_linear_activation_backward(dA, cache, activation,W,lambd):
        #dZ= (n^[l],m)
    if (activation == relu):
        dZ = dA * (cache["Z"] > 0)
    if  (activation == sigmoid):
        dZ=dA* cache["A"]*(1-cache["A"])

    dA_prev,dW,db=L2_linear_backward(dZ, cache,W,lambd)
    return dA_prev,dW,db #dA_prev= (n^[l],m) dW=(n^[l],n^[l-1]) db=(n^[l],1)
        
#모델 역전파 
def L2_L_model_backward(ZL, Y, caches,parameters,lambd):
     #ZL= (n^L,m)  Y= (1,m)
    grads={}
    L= len(caches)

    dZ = sigmoid(ZL) - Y
    dA_prev, dW, db = L2_linear_backward(dZ, caches[f"{L}"],parameters[f"W{L}"],lambd)

    grads[f"dA{L-1}"] = dA_prev
    grads[f"dW{L}"] = dW
    grads[f"db{L}"] = db

    for i in range(L-1, 0, -1):
        cache=caches[f"{i}"]
        activation=cache["activation"]
        dA_prev ,dW,db=L2_linear_activation_backward(dA_prev,cache,activation,parameters[f"W{i}"],lambd)
        grads[f"dA{i-1}"]=dA_prev
        grads[f"dW{i}"]=dW
        grads[f"db{i}"]=db

    
    return grads #dW=(n^[l],n^[l-1]) db=(n^[l],1)




def make_field(n, seed, flip=0.10, amp=0.25, freq=4.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.8, 0.8, size=(n, 2))
    y = (X[:, 1] > amp * np.sin(freq * X[:, 0]) + 0.05).astype(int)
    y = np.where(rng.random(n) < flip, 1 - y, y)
    return X.T, y.reshape(1, -1)

def plt_data_show(X,Y,amp=0.25,freq=4.0,title=None):
    x1 = np.linspace(-0.8, 0.8, 400)
    x2 = 0.25 * np.sin(4.0 * x1) + 0.05

    plt.figure()
    plt.scatter(X[0], X[1], c=Y.ravel(), cmap="coolwarm", vmin=0, vmax=1, s=15)
    plt.plot(x1, x2, "k--", label="True boundary")

    if title != None:
        plt.title(title)

    plt.legend()
    plt.tight_layout()
    plt.show()

def regular_L_layer_model(X, Y, layer_dims, num_iterations, learning_rate, X_test, Y_test,parameters=None,lambd=0.07):
    #X=(n^[0],m) Y = (1,n)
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
        "accuracy_iterations":[]
    }
    _, ZL_initial, _ = L_model_forward(X, parameters)
    history["initial_train_cost"] = L2_compute_cost(ZL_initial, Y,parameters,lambd)


    for i in range(num_iterations):
        AL,ZL,caches=L_model_forward(X, parameters)
        grads=L2_L_model_backward(ZL, Y, caches,parameters,lambd)
        parameters=update_parameters(parameters,grads,learning_rate)


        #비용 계산 
        AL,ZL,caches_cost_train=L_model_forward(X, parameters)
        AL,ZL,caches_cost_test=L_model_forward(X_test, parameters)

        append_cost_function=L2_compute_cost(caches_cost_train[f"{L-1}"]["Z"], Y,parameters,lambd)
        test_cost_function=compute_cost(caches_cost_test[f"{L-1}"]["Z"], Y_test)

        history["cost_list"].append(append_cost_function)
        history["test_cost_list"].append(
            test_cost_function
        )

        if((i+1)%1==0):
            predict_train = predict(parameters, X)
            predict_test = predict(parameters, X_test)

            history["accuracy_iterations"].append(i + 1)
            history["train_accuracy"].append(np.mean(predict_train == Y))
            history["test_accuracy"].append(np.mean(predict_test == Y_test))

    return parameters, history

def history_to_print_W(history,parameters,title=None):
    squared_weights = 0.0

    for name, W in parameters.items():
        if name.startswith("W"):
            squared_weights += np.sum(W ** 2)

    if title == None:
        print(title, "최종 W 크기", squared_weights)
        print("최종 훈련 정확도: ", history["cost_list"][-1])
        print("최종 시험 정확도: ",history["test_cost_list"][-1])
        print("훈련 정확도: ", history["train_accuracy"][-1])
        print("시험 정확도: ",history["test_accuracy"][-1])
        print("\n")


    if title != None:
        print(title, "최종 W 크기", squared_weights)
        print(title,"최종 훈련 비용: ", history["cost_list"][-1])
        print(title,"최종 시험 비용: ",history["test_cost_list"][-1])
        print(title,"훈련 정확도: ", history["train_accuracy"][-1])
        print(title,"시험 정확도: ",history["test_accuracy"][-1])
        print("\n")

    return ""



from utils.grad_check import grad_check
def gradient_checks_test(X,Y,lambd):
    #초기 파라미터 설정
    layer_dims = [2, 4, 3, 1]
    L=len(layer_dims)
    parameters={}
    rng = np.random.default_rng(0)
    np.random.seed(0)
    for l in range(1,L):
        parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2.0 / layer_dims[l-1])
        parameters[f"b{l}"] = rng.normal(size=(layer_dims[l], 1)) * 0.1
    
    #데이터 준비


    indices = np.random.permutation(X.shape[1])[:20]
    X_shuffled = X[:, indices]
    Y_shuffled = Y[:, indices]

    #기울기 계산 
    AL,ZL,caches=L_model_forward(X_shuffled,parameters)
    grads=L2_L_model_backward(ZL,Y_shuffled,caches,parameters,lambd)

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

        _, ZL, _ = L_model_forward(X_shuffled, restored_parameters)
        return L2_compute_cost(ZL, Y_shuffled,restored_parameters,lambd)
    
    #실제 기울기 검증 
    theta=flatten_parame(parameters)
    error=grad_check(theta_cost_function,theta,analytic_grad,epsilon=1e-5)

    return error

def main():
    np.random.seed(1)
    train_X, train_Y = sklearn.datasets.make_circles(n_samples=300, noise=.05)
    np.random.seed(2)
    test_X,  test_Y  = sklearn.datasets.make_circles(n_samples=100, noise=.05)
    train_X, test_X = train_X.T, test_X.T
    train_Y, test_Y = train_Y.reshape(1, -1), test_Y.reshape(1, -1)


 #   print(train_X.shape)
 #   plt_data_show(train_X,train_Y,title="train")
 #   plt_data_show(dev_X,dev_Y,title="dev")
 #   plt_data_show(test_X,test_Y,title="test")


    # 가중치 초기화
    layer_dims=[2, 16, 16, 1]
#    parameters_zero=initialize_parameters_deep(layer_dims,method="zero")
#    _,history_zero=L_layer_model(train_X, train_Y, layer_dims, 15000, 0.01, test_X, test_Y,parameters_zero)
#    history_to_print(history_zero,title="zero 초기화 ")

#    parameters_randn=initialize_parameters_deep(layer_dims,method="randn")
#    _,history_randn=L_layer_model(train_X, train_Y, layer_dims, 15000, 0.01, test_X, test_Y,parameters_randn)
#    history_to_print(history_randn,title="randn 초기화 ")

#    parameters=initialize_parameters_deep(layer_dims)
#    _,history=L_layer_model(train_X, train_Y, layer_dims, 15000, 0.01, test_X, test_Y,parameters)
#    history_to_print(history,title="He 초기화 ")


    train_X, train_Y = make_field(150,  0)
    dev_X,   dev_Y   = make_field(1000, 1)
    test_X,  test_Y  = make_field(1000, 2)

    #비용함수 테스트
    layer_dims=[2, 16, 16, 1]
    parameters=initialize_parameters_deep(layer_dims)
    AL,ZL,caches=L_model_forward(train_X,parameters)
    J=L2_compute_cost(ZL,train_Y,parameters,0.7)
    print("정규화 비용값 테스트: ", J)

    #L2 정규화 역전파 테스트 
    error=gradient_checks_test(train_X,train_Y,0.07)
    print("L2_기울기 오차: ", error)

    #람다 값 찾기 
    layer_dims = [2, 20, 3, 1]
    parameters,history=regular_L_layer_model(train_X, train_Y, layer_dims, 30000, 0.3, dev_X, dev_Y,lambd=0.7)

    parameters=initialize_parameters_deep(layer_dims)
    parameters,history=L_layer_model(train_X, train_Y, layer_dims, 30000, 0.3, dev_X, dev_Y,parameters)
    history_to_print_W(history,title="환원 검증용: ")

    lambds=[0,0.1,0.7,3,30]

    for i in lambds:
        parameters,history=regular_L_layer_model(train_X, train_Y, layer_dims, 30000, 0.3, dev_X, dev_Y,lambd=i)
        history_to_print_W(history,parameters,title=f"{i} lambda 값: ")



if __name__ == "__main__":
    main()