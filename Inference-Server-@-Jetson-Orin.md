### AI model inference local server (@ jetson orin)

<img width="871" height="554" alt="image" src="https://github.com/user-attachments/assets/d39ee949-9932-492e-bc4e-1edae1cdc03a" />


- **POST /image**
    - 촬영한 이미지를 서버로 전송 (**fastapi**)
    - 이미지를 받아서 **yolo (object detection)** + **sam (inference segmentation)** 진행
- **GET /masks**
    - masked images 반환해서 QT프로그램으로 반환
- 비동기로 이미지 AI model inference와 3D recon 동시에 진행
    - 이미지 전송 ~ 마스킹 이미지 반환까지 걸리는 시간: 약 5430ms
    - QT에서 3d reconstruction하는 시간: 약 1250ms
    
    → 모델 추론시간이 3d reconstruction에비해 너무 시간이 많이 걸리는 문제 발생 
    
    → [해결방법] model optimization 적용 (e.g., TensorRT)
    
- **TensorRT**: nvidia가 만든 deep learning inference optimization library
    
    <img width="814" height="438" alt="image 1" src="https://github.com/user-attachments/assets/f5c94b8b-1a26-4a08-aae7-e9e96d329d13" />

    reference: [https://docs.ultralytics.com/integrations/tensorrt/](https://docs.ultralytics.com/integrations/tensorrt/)

    - pytorch, tensorflow, onnx와 같은 학습 프레임워크에서 학습된 모델을 불러와서 gpu (특히 nvidia gpu) 상에 최대한 빠르게, 적은 메모로도 실행할 수 있도록 모델 포맷을 변환, **최적화해서** 실행할 수 있도록 해주는 엔진 (tensorrt  format으로 바꾸는 것을 engine build라고 함)

    - 한 번 build된 engine, tensorrt 포맷의 모델은 build한 device에서만 활용 가능. 다른 device에서 추론시 해당 device에서 다시 rebuild해야함.
        
        [최적화 기법]
        
        - layer fusion: 여러 연산을 합쳐서 gpu메모리 접근 줄임
        - precision calibration: fp32 → fp16, int8로 낮춰 속도 향상, 메모리 절약
        - kernel auto-tuning: gpu 아키텍처에 맞는 최적 커널 자동 선택
        - dynamic tensor memory: 실행 중 메모 재사용, 효율 극대화
        
        [실행]
        
        - tensorrt format으로 변환된 엔진은 cuda/cudnn 기반으로 gpu에 바로 올려서 초고속 추론 가능
    - 장점
        - 원래 fp32추론 대비 2~10 가속 가능
        - 효율적이고, nvidia gpu친화적
        - 다양한 학습 프레임워크 지원: 토치→ onnx → tnesorrt, tensorflow → tf-trt등
    - 단점
        - nvidia gpu전용임
        - 모델 변환 과정에서 일부 연산은 지원 안함
        - 학습 지원 안함. 다른 학습 프레임워크에서 무조건 학습까지 완료해야함. 추론 전용임

- **onnx (open neural network exchange)**
    <p align="center">
        <img src="https://github.com/user-attachments/assets/fa8ecf02-e6c5-4486-9477-c94e0d8518bd" alt="image 2" width="49%"/>
        <img src="https://github.com/user-attachments/assets/89f85881-8b7e-4131-b791-406a5c507d63" alt="image 3" width="49%">
    </p>

    reference: [https://docs.ultralytics.com/integrations/onnx/#onnx-and-onnx-runtime](https://docs.ultralytics.com/integrations/onnx/#onnx-and-onnx-runtime)

    - onnx: 딥러닝 모델을 프레임워크에 구애받지 않고 학습하고 배포하기 위한 표준 모델 파일 형식 + 연산 규격(opset)
    - 장점
        - 이식성: 어느 학습 프레임워크에서 학습했던 같은 onnx그래프로 교환 가능
        - 배포 용이성: onnx runtime, tensorrt, openvino, coreml등으로 쉽게 로드 및 최적화가 가능함
        - 최적화 및 양자화: 그래프 최적화, fp16, int8등 하드웨어 맞춤 최적화 생태계가 넓음
    - 구성 요소
        - IR (intermediate representation): 노드(연산자) 그래프+tensor( shape, type)+상수(weight)
        - opset버전: 연산자 사양의 버전. 학습 프레임워크와 런타임의 호환하는데 핵심 요소
        - 도메인: 표준 연산자(ai.onnx)외 확장 연산자 도메인 가능 (커스텀 op)
    - 단점
        - opset불일치: export한 opset을 대상 runtime이 지원해야함
            - onnx runtime은 engine 실행기임 → 백엔드 중 하나
            - 주 용도는 배포. 학습은 다른 프레임워크 이용 (e.g., PyTorch, TensorFlow, ...)
            - ir version이랑 opset version은 서로 다른 개념임!!
        - 최신/특수 연산은 변환 실패 → 모델 코드를 onnx친화적으로 수정하거나 custom op로 개조해야함
        - 동적 shape: 설정 까다로움. 이거 잘 설정하지 않으면 성능 저하 및 빌드 실패로 이어질 수 있음
        - 제어 흐름/후처리: 복잡한 파이썬 로직은 그래프화하기 어려움 → 전처리/후처리 분리 권장
    

### object detection and instance segmentation

1. **object detection (pt → engine)**
    1. yolov11
    2. yolov8
    
    → real-time을 위한 object detection model중에는 yolo 만한게 없음…
    
    → [ultralytics](https://docs.ultralytics.com/): model training, inference, integration, model format 변경하는것 등 라이브러리 함수들이 아주 잘 돼있음.
    
    → yolo도 onnx export, engine build 둘 다 가능
    
    → sam과 다르게 onnx를 거치지 않고도 engine build 가 가능함
    
    → jetson orin에서 engine 빌드하면 안했을때랑 상당한 inference time 차이를 보임. 특히 후처리 부분에서 엔진빌드하면 inference time이 많이 줄어드는 것을 확인할 수 있었음. 근데 후처리 뿐만아니라 전반적으로 inference time이 잘 줄어든다.
    
    → roboflow로 무료로 annotation 후 yolo 학습 데이터 포맷으로 export 가능 (5000장까지 무료)
    
    - 처음에 caster block할때 평평한 곳에서 1층만 쌓은 데이터만 촬영해서 어노테이션 진행하고 학습했더니 2층짜리로 무더기로 있는 데이터에서는 inference 성능이 덜어져서 shear augmentation을 추가했더니 성능이 올라감
    
    **[how to export pt-to-tensorrt]**
    
    - ultralytics로 export 하면 됨. library로 쉽게 export할 수 있음
        - export cli example: `yolo export model=<model path> format=engine half=True dynamic=True imgsz=640`
        - opset = 17
        - inference test results
            
            
            |  | **format** | **preprocess** | **inference** | **postprocess** |
            | --- | --- | --- | --- | --- |
            | yolov11.pt | pytorch | 8.5ms | 332.9ms | 196.9ms |
            | **yolov11.engine** | tensorrt | **7.4ms** | **13.8ms** | **13.3ms** |

2. **instance segmentation (pt → onnx → trt)**
    - SAM
    - MobileSam
    - FastSAM

    1. **sam (https://github.com/facebookresearch/segment-anything)**
        
        
        <img width="80%" alt="image 4" src="https://github.com/user-attachments/assets/57a4c65e-4c12-4107-8b44-d7d74bc27cc4" />
        
        1. fine-tuning 안됨. 할 필요도 없음. 왜냐면 메타에서 엄청난 대규모 데이터로 이미 잘 학습시켜놨기 때문에, **prompt (bbox, point, etc.)** 만 잘 주면 됨 
            
            → 그래서 prompt로 bbox랑 point를 주려고 yolo를 학습함. 
            
            → segmentation이 필요한 object를 yolo로 학습시키고, yolo의 results에서 bbox및 center points를 추출해서 이 results를 prompt로 입력하여 mask 추출
            
            <img width="725" height="581" alt="image 5" src="https://github.com/user-attachments/assets/4bb82bda-9111-4067-a26c-b93a42f39de7" />
            
            → center point 만 주는 것 보다 bbox를 같이 줄 때 mask가 좀 더 잘 됐음
            
        2. vit-h 이미지 인코더 기준으로 추론할때 vram 8기가 아슬아슬하게 가능
        3. 이미지 인코더: vit-h, vit-l, vit-b
        4. onnx format 지원 가능
        5. image encoding에서 시간이 엄청 걸림. mask decoder나 prompt encoder는 오히려 얼마 안걸림
        6. sam = image encoder + prompt mask decoder 인데 image encoder가 엄청 무겁고 오래걸려서 image encoder랑 prompt mask decoder를 분리해서 engine build를 시도함
        
        **[Results]**
        
        - **image encoder embedding 은 원본 + prompt mask decoder (engine build)**
            
            <img width="730" height="589" alt="image 6" src="https://github.com/user-attachments/assets/3985359a-739c-482f-a1a9-272aafa7953c" />
            
            → decoder만 engine build해서 성능은 괜찮지만, 역시나 image encoder때문에 엄청 오래걸림. 인텔 pc에서는 이정도는 아닌데 orin에서는 차이가 심함. orin의 공유 메모리 구조때문인듯.
            
        - **image encoder (engine build) + prompt mask decoder (engine build)**

            <img width="730" height="589" alt="image 7" src="https://github.com/user-attachments/assets/43a6db0f-9056-4718-b662-57d6b1687cc4" />
            
            → 둘다 engine build했는데 상당한 성능 저하를 보임. 추론 시간은 줄어들긴했는데 engine build하면서 모델 내부 네트워크나 computational graph가 깨지면서 encoding이 제대로 진행이 안돼서 계산량도 줄어들고 inference도 제대로 안돼서 inference time도 살짝 줄어든 것으로 보임.
            
            → SAM을 engine build하여 tensorrt로 변경하는 것은 orin에서의 inference performance를 유지하면서 inference time을 줄이는데는 어렵다 판단하여 mobilesam 시도
            
    2. **mobilesam ([https://github.com/ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM))**
        1. finetuning: 공식 코드는 없고 비공식 코드만 있어서 비공식 코드를 활용하여 fine-tuning진행하였으나, 학습이 효과가 없고 성능은 더 악화됨.
            
            <img width="732" height="1023" alt="image 8" src="https://github.com/user-attachments/assets/a171d6b6-1aee-4351-bf52-7dc085a24e71" />
            
        2. 성능도 별로
        3. 메리트가 없음
        
        - 다른 segmentation models: detectron2, maskDINO (a100), BEiT3, Mask2Former 등의 모델을은 다 vram이 넘쳐서 실행 불가 (최소 24기가 필요)
            
            그래서 다른 segmentation models를 찾다가 fastsam모델 발견하여 시도함.
            
            yolo seg라는 모델도 시도하였으나 성능이 너무 안좋음.
            
        
        <img width="732" height="1061" alt="image 9" src="https://github.com/user-attachments/assets/71b0e023-11f0-41e8-9ec8-3bcdac495623" />

        
    3. **yolo seg fine-tuning**
        
        성능이 너무너무너무너무 안좋음
        
        1. yolo8s-seg w/ augmentation
            <p align="center">
                <img src="https://github.com/user-attachments/assets/12efe0ef-3037-454a-b0a4-3fcfb1c5086f" alt="image 10" width="49%">
                <img src="https://github.com/user-attachments/assets/d9ce3ae5-67ea-4345-b12a-2def531cba53" alt="image 11" width="49%">
            </p>
            
        2. yolo8s-seg w/o augmentation
            <p align="center">
                <img alt="image 12" src="https://github.com/user-attachments/assets/52d5c120-4c58-4ef6-8f92-ad9ac0f9d102" width="49%"/>
                <img src="https://github.com/user-attachments/assets/2c30c339-1232-4101-a304-afabb3b27cc3" alt="image 13" width="49%">
            </p>
          
            
        3. yolo11s-seg w/ 150 images and augmentation
            
            <p align="center">
                <img src="https://github.com/user-attachments/assets/e289dfff-9c86-4e2c-ba70-1d41d88514a3" alt="image 14" width="49%"/>
                <img src="https://github.com/user-attachments/assets/dbce5bb3-feed-413f-bf1c-2f229b967b6e" alt="image 15" width="49%">
            </p>
                       
        4. yolo11s-seg fine-tuning w/ 150 images (annotation: SAM으로 진행)
            
            <img alt="image 16" src="https://github.com/user-attachments/assets/9251884a-b7ef-4ffd-b192-d3981e71fe41" width="49%"/>
            
        5. yolo11s-seg w/ 50 images (manually annoatated) GPU mem: about 5GB

            <p align="center">
                <img src="https://github.com/user-attachments/assets/18acf9a7-84d5-4090-853c-f2f52f1263af" alt="image 17" width="49%"/>
                <img src="https://github.com/user-attachments/assets/5822abf4-8270-4177-ad7d-5e29c9e9cf1f" alt="image 18" width="49%">
            </p>
            
    4. **fastsam (yolo-seg기반): 최종 선택된 모델 ([https://github.com/CASIA-IVA-Lab/FastSAM?tab=readme-ov-file](https://github.com/CASIA-IVA-Lab/FastSAM?tab=readme-ov-file))**
        
        <img width="840" height="645" alt="image 19" src="https://github.com/user-attachments/assets/04f02569-400e-48aa-bc1f-f7be3282552c" />
        
        Orin에서 모델 inference 서버 구현시 inference time이 너무 오래걸려서 추론 성능은 유지한 채 추론 시간을 단축하기위해 fastsam 테스트 진행
        
        1. bbox를 prompt로 넣어준 경우
        
            <p align="center">
                <img src="https://github.com/user-attachments/assets/fbc13059-1dc5-4a88-84f1-5d00c990f7f6" alt="image 20" width="49%"/>
                <img src="https://github.com/user-attachments/assets/129117a8-3bea-4e6f-90f9-730c33a16fdf" alt="image 21" width="49%">
            </p>

        2. prompt 안준 경우 (segment everything)
            
            <img width="80%" alt="image 22" src="https://github.com/user-attachments/assets/42235a3a-9605-40ab-a84f-4fb25e15b43c" />
            
        3. detection하고자 하는 object만 prompt로 넘겨주기 위해, yolov11을 학습시켜서 앞단에 추가함 
        4. fastsam engine build 진행

           Refer from [(https://github.com/ChuRuaNh0/FastSam_Awsome_TensorRT)](https://github.com/ChuRuaNh0/FastSam_Awsome_TensorRT)
            
            <img width="730" height="659" alt="image 23" src="https://github.com/user-attachments/assets/6fd6fe1c-4f12-42ff-ba55-245cb672a341" />
            
            → 기존에 Orin에서 거의 5초 걸리던 segmentation을 1초까지 줄임
            
            <img width="80%" alt="image 24" src="https://github.com/user-attachments/assets/151d1865-70b5-4c85-9c13-00e868ba0f3e" />
            
            → 1초 내로 object detection & instance segmentation 완료하여 3d reconstruction과 비슷한 시간이 소요되도록 함 

            → 하지만 주사위 윗부분만 segmentation하는 경우와 정육면체 전체를 다 segmentation하는 경우가 섞여있어서 fine-tuning 해야할 필요가 있어서 이를 시도함
            
        5. fastsam fine-tuning code 사용해서 dice위에 top부분만 segmentation annotation 진행
            1. fastsam pt → onnx → trtexec (tensorrt engine)
            2. fastsam_dice.trt파일로 engine build @ jetson orin (엔진 빌드에 약 1시간-1시간 반 정도 소요됨)
            3. **inference (object detection + instance segmentation) exec. time: 458.60 ms**
                
                <img width="80%" alt="image 25" src="https://github.com/user-attachments/assets/0d629240-5d25-40d3-817c-2c4cb9a7f1bb" />
                
                1. yolov11.engine (object detection): 59.46 ms
                2. fastsam.trt (instance segmentation)
                    1. AIS (All instance segmentation): 266.02 ms
                    2. PGS (Prompt guided segmentation): 78.09 ms
            4. fastsam bbox남는 이슈 발생
                
                <img width="80%" alt="image 26" src="https://github.com/user-attachments/assets/fea5b0f8-f248-47b9-96ad-f81d3e472213" />
                
                → 발생하는 이유: 학습 데이터의 exposure time이랑 inference input의 exposure time이 다르고 나무 주사위랑 나무 쟁반의 질감이 비슷해서 연결되어 segmentation됨. 

                → 더불어 fastsam은 다른 segmentation model들과 달리 bbox를 활용하여 segmentation을 진행하여 bbox주변 영역에 masking이 남는 이슈가 발생함.
                
                → image post processing을 통해서 object(foreground)와 background의 대비가 뚜렷하게 하여 해결
                    - (1) 밝기 조절, (2) 밝기+대비 조절, (3) 감마 보정 시도
                
                <img width="886" height="954" alt="image 27" src="https://github.com/user-attachments/assets/29a37936-1979-4f8e-a9f1-1896c692054b" />
                
                → gamma correction이 exposure time 이랑 비슷한 후처리 효과

            [결론] inference performance, time을 고려하였을 때 FastSAM모델을 TensorRT로 변환하여 추론하는 것이 Jetson Orin에서 가장 적합하였음.