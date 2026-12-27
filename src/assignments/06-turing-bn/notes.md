# hyperparameter turing , batch-Normalization , softmax

## 1. 구현 요약 


## 2. softmax

### 2.1 softmax 구현 검증 

<hr>

#### 2.1.1 softmax 함수 검증 

**최댓값 차감 o**

코드

```
    Z=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
    A=softmax(Z)
    print(np.sum(A,axis=0))
```

실행결과

> 소프트맥스 함수 검증:  [1. 1. 1.]

<hr>

**최댓값 차감 x**

코드

```
        Z_no=np.array([[1000., 1, -1000], [999, 2, -1001], [0, 3, -999]])
        A_no=softmax_no_max_minus(Z_no)
        print("소프트맥스 함수 검증(정규화 x): ",np.sum(A_no,axis=0))
```

실행 결과

> 소프트맥스 함수 검증(최대값 차감 x):  [nan  1. nan]

<hr>

#### 2.1.2 Softmax 회귀의 0 초기화 시 초기 비용 검증

코드 

```
        layer_dims = [64, 10]

        parameters_zero=initialize_parameters_deep(layer_dims,method="zero")

        parameters,history=mini_batch_muticlass_L_layer_model(train_X,train_y,layer_dims,1000,0.01,dev_X,dev_y,300,parameters=parameters_zero)

        print("초기 비용: ", history["initial_train_cost"])
```

실행결과 

> 초기 비용:  2.3025850929940463

<hr>

#### 2.1.3 기울기 검증
 
**실행 결과**

> 다중 클래스 기울기 검증 상대 오차:  1.2651713406040753e-10

<hr>

#### 2.1.4 환원 검증

| softmax 학습률 | W[1] − W[0] 과 w 의 최대 차이 |  b[1] − b[0] 과 b 의 최대 차이 | 시험 데이터에서 클래스 1 확률의 최대 차이 | 
| ---: | ---: | ---: | ---: | ---: | ---: | 
| 0.5 | 0.3723 | 0.0701 | 0.0445 |
| 0.25 | 1.1102e-15 | 5.5511e-15 | 1.1102e-15 |

<hr>

### 2.2 결과 표 

| 모델 | 0회 시점 비용 | 최종 비용 | 학습 정확도 | dev 정확도 ||
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [64, 10] | 2.30258 | 0.1376 | 98% | 96.6% |
| [64, 32, 10] | 2.41065 | 0.65475 | 99.9% | 96.9% |

<hr>

### 2.3 질문

