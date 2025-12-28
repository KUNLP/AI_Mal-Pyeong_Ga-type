import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import json

class ModelHandler:
    """
    모델을 로드하고 텍스트 생성을 담당하는 클래스
    """
    
    def __init__(self, model_path, device=0):
        """
        모델 핸들러 초기화
        
        Args:
            model_path (str): 모델 경로
            device (int): 사용할 장치 번호
        """
        
        self.device = device  # device 속성 저장
        
        tokenizer_kwargs = {
            # "local_files_only": True,
            "trust_remote_code": True,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>") if self.tokenizer.convert_tokens_to_ids("<|eot_id|>") else self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        ]
        print("토크나이저 로드 완료")
        
        model_default_kwargs = {
            "device_map": device,
            # "local_files_only": True,
            "trust_remote_code": True,
            "quantization_config": BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=False,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
            )
        }
        
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_default_kwargs)
        self.model.eval()
        print("모델 로드 완료")

    def generate(self, prompt, **kwargs):
        """
        텍스트를 생성합니다.
        
        Args:
            prompt (str): chat template로 변환된 프롬프트
            **kwargs: model.generate에 전달할 파라미터들
            
        Returns:
            str: 생성된 텍스트
        """
        
        if self.model is None:
            raise ValueError("모델이 로드되지 않았습니다.")
        if self.tokenizer is None:
            raise ValueError("토크나이저가 로드되지 않았습니다.")
        
        
        
        # 기본값 설정
        default_kwargs = {
            "max_new_tokens": 512,
            "repetition_penalty": 1.05,
            "temperature": 0.7,
            "top_p": 0.9,
            "num_return_sequences": 1,
            "do_sample": True,
            "eos_token_id": self.terminators,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        
        # kwargs로 전달된 값들로 기본값 업데이트
        default_kwargs.update(kwargs)
        
        # do_sample 조건부 설정
        if default_kwargs.get("num_return_sequences", 1) == 0:
            default_kwargs["do_sample"] = False
        
        try:
            with torch.no_grad():
                outputs = self.model.generate(prompt, **default_kwargs)
        except Exception as e:
            print(f"텍스트 생성 오류: {e}")
            return None
            
        return outputs
    