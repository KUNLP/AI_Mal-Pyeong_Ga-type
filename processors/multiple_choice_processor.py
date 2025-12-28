from collections import Counter
import random, numpy, torch, re
from typing import Dict, Any


SYSTEM_PROMPT = (
    "너는 한국문화에 대한 전문적인 지식을 갖춘 인공지능 언어모델이다. "
    "너의 임무는 사용자가 제시한 다양한 정보와 질문을 바탕으로, "
    "한국의 전통문화, 역사, 사회, 가치관, 과학기술 등 다양한 분야에 대해 설명문 형식으로 응답하는 것이다.\n"
)

USER_PROMPT = (
    "먼저 질문에 *요지*가 무엇인지 파악하시오.\n"
    "질문과 선택지, 유형, 세부 영역, 주제어를 보고 알고 있는 지식을 바탕으로 *정답을 지지하는 근거 문장(설명문)*을 한 문장 또는 두 문장 이내로 간결하게 생성하시오.\n"
    "주제어는 정답과 밀접한 관련이 있으며, 주제어가 정답과 같을 수 있습니다.\n"
    "주제어를 참고하여 설명문을 생성하시오.\n"
    "정답 선택지는 왜 정답인지에 대한 근거를, 오답 선택지는 왜 오답인지에 대한 근거를 명확히 제시하여 문장을 생성하시오.\n"
    "항상 각 생성답변의 정답 숫자 작성은 생성된 내용을 참고하여 최종적으로 정답이라고 생각되는 숫자를 제시하시오.\n"
    "출력 형식은 다음과 같습니다. ex. 근거 문장 정답: 정답 숫자 \n"
    '※ "근거 문장", "설명", "참고", "예시" 등 부가적인 안내 문구 없이, 오직 실제 근거 문장만 출력하시오.\n'
    "**절대로 선택지로 언급되지 않은 선택지를 정답으로 선택하지 마시오.**\n"
    "절대 질문의 **요지**를 잊지 말고 이상한 답변을 하지 마시오.\n"
    "질문의 **요지**에 맞는 답변을 해야 합니다.\n"
)

def extract_question_and_choices(question):
    # 기존 선다형 처리 (숫자 기호 1, 2, 3, 4)
    parts = re.split(r'\d+\\t', question)
    q = parts[0].replace('\\n', '\n').strip()
    choices = [choice.strip() for choice in parts[1:]]
    
    # "1. 선택지1, 2. 선택지2, ..." 형태의 문자열로 변환
    choices_str = ", ".join([f"{i+1}. {choice}" for i, choice in enumerate(choices)])

    return q, choices_str

def choices_filter(output_text, filtered_choices_str):
    # 1. 정답 파싱: '정답:' 뒤 숫자 또는 마지막 숫자 추출
    m = re.search(r'정답:\s*(\d+)', output_text)
    if m:
        return m.group(1)
    # 2. "정답은 ~3번~ 입니다." 패턴 
    m2 = re.search(r'정답은[^\d]*(\d+)\s*번[^\d]*', output_text)
    if m2:
        return m2.group(1)
    # 3. "따라서, ~3번 ~입니다." 패턴 
    m3 = re.search(r'따라서[^\d]*(\d+)\s*번[^\d]*', output_text)
    if m3:
        return m3.group(1)
    # 4. "선택지 ~3번~ 입니다" 패턴 (m5)
    m4 = re.search(r'선택지[^\d]*(\d+)\s*번[^\d]*', output_text)
    if m4:
        return m4.group(1)
    # 5. 마지막 숫자가 선택지 번호인지 확인 (1-4 범위)
    m5 = output_text.strip().split('\n')[-1].strip()  # 단어 경계로 숫자만 추출
    if len(m5) == 1 and m5.isdigit() and 1 <= int(m5) <= 5:
        return m5
    else:
        # 선택지 번호가 아닌 경우 건너뛰기|
        pass

    # 6. 마지막 출력 줄을 선택지 번호와 내용에 매핑한 딕셔너리 생성
    m6 = output_text.strip().split('\n')[-1].strip() 
    if m6:
        choice_dict = {}
        choices = filtered_choices_str.split(', ')
        for choice in choices:
            if '.' in choice:
                num, text = choice.split('.', 1)
                choice_dict[num.strip()] = text.strip()
        for num, text in choice_dict.items():
            if m6 == text:
                return num 
    return None

def parse_choices(choices_str):
    """
    선택지 문자열을 파싱하여 번호와 내용을 매핑한 딕셔너리를 반환합니다.
    
    Args:
        choices_str (str): "1. 서울, 2. 부산, 3. 대구, 4. 인천" 형태의 선택지 문자열
        
    Returns:
        dict: {번호: 선택지내용} 형태의 딕셔너리
    """
    choice_items = [c.strip() for c in choices_str.split(",") if c.strip()]
    choice_dict = {}
    for item in choice_items:
        m = re.match(r"(\d+)\.\s*(.*)", item)
        if m:
            num, text = m.group(1), m.group(2).strip()
            choice_dict[num] = text
    return choice_dict

class MultipleChoiceProcessor:
    """선다형 문제 처리기"""
    
    def __init__(self, model_handler):
        self.model_handler = model_handler
        seed = 777
        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _first_stage_inference(self, question_data):
        """
        1차 추론을 수행합니다.
        
        Args:
            question_data: 질문 데이터
            
        Returns:
            tuple: (answers, parsed_answers, outputs)
        """
        
        question = question_data['input']['question']
        category = question_data['input']['category']
        domain = question_data['input']['domain']
        topic_keyword = question_data['input']['topic_keyword']
        
        q, choices_str = extract_question_and_choices(question)
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT}
        ]
        user_final = f"# 유형: {category}\n# 세부 영역: {domain}\n# 주제어: {topic_keyword}\n# 질문: {q}\n"
        user_final += f"선택지: {choices_str}\n"
        user_final += "# 답변:"
        messages.append({"role": "user", "content": user_final})
        
        prompt = self.model_handler.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        
        generate_kwargs = {
            "repetition_penalty": 1.05,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "max_new_tokens": 512,
            "num_return_sequences": 5,
        }
        
        outputs = self.model_handler.model.generate(
            prompt.to(self.model_handler.device),
            **generate_kwargs
        )
        
        parsed_answers = []
        for i in range(outputs.shape[0]):
            output_text = self.model_handler.tokenizer.decode(outputs[i][prompt.shape[-1]:], skip_special_tokens=True).strip()
            if output_text.startswith("답변: "):
                output_text = output_text[4:]
            elif output_text.startswith("답변:"):
                output_text = output_text[3:]
            parsed_result = choices_filter(output_text, choices_str)
            if parsed_result is not None:
                parsed_answers.append(parsed_result)
        
        return parsed_answers

    def _second_stage_inference(self, question_data, renumbered_choices):
        question = question_data['input']['question']
        category = question_data['input']['category']
        domain = question_data['input']['domain']
        topic_keyword = question_data['input']['topic_keyword']
        
        q, choices_str = extract_question_and_choices(question)
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT + f"유형: {category}\n세부 영역: {domain}\n주제어: {topic_keyword}\n질문: {q}\n선택지: {', '.join([f'{idx}. {text}' for idx, text in renumbered_choices.items()])}\n"}
        ]
        prompt = self.model_handler.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        
        generate_kwargs = {
            "repetition_penalty": 1.2,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "max_new_tokens": 512,
            "num_return_sequences": 5,
        }
        
        outputs = self.model_handler.model.generate(
            prompt.to(self.model_handler.device),
            **generate_kwargs
        )
        
        results = []
        for i in range(outputs.shape[0]):
            output_text = self.model_handler.tokenizer.decode(outputs[i][prompt.shape[-1]:], skip_special_tokens=True).strip()
            parsed_result = choices_filter(output_text, choices_str)
            
            if parsed_result is not None:
                results.append(parsed_result)
        
        return results
    
    def _third_stage_inference(self, question_data, tied_answers_texts):
        question = question_data['input']['question']
        category = question_data['input']['category']
        domain = question_data['input']['domain']
        topic_keyword = question_data['input']['topic_keyword']
        
        q, choices_str = extract_question_and_choices(question)
        
        tied_choices_str = ", ".join([f"{i+1}. {text}" for i, text in enumerate(tied_answers_texts)])
        user_content = USER_PROMPT
        user_content += f"유형: {category}\n"
        user_content += f"세부 영역: {domain}\n"
        user_content += f"주제어: {topic_keyword}\n"
        user_content += f"질문: {q}\n"
        user_content += f"선택지: {tied_choices_str}\n"
        user_content += "정답: "
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ]
        prompt = self.model_handler.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        generate_kwargs = {
            "repetition_penalty": 1.2,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "max_new_tokens": 512,
            "num_return_sequences": 5,
        }
        
        outputs = self.model_handler.model.generate(
            prompt.to(self.model_handler.device),
            **generate_kwargs
        )
        
        results = []
        for i in range(outputs.shape[0]):
            output_text = self.model_handler.tokenizer.decode(outputs[i][prompt.shape[-1]:], skip_special_tokens=True).strip()
            parsed_result = choices_filter(output_text, tied_choices_str)
            if parsed_result is not None:
                results.append(parsed_result)
        return results
    
    def process_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        # 1차 추론 수행
        first_stage_predicts = self._first_stage_inference(question_data)
        
        
        # 1차 추론 결과 중 예측 번호 유효성 검사 및 예측 번호 수정
        _, choices_str = extract_question_and_choices(question_data['input']['question'])
        choice_dict = parse_choices(choices_str)
        
        # choice_dict에 존재하는 유효한 예측만 필터링
        first_stage_valid_predicts = [idx for idx in set(first_stage_predicts) if idx in choice_dict]
        
        # 모든 예측이 같으면 2차 추론 없이 정답 결정
        if len(set(first_stage_valid_predicts)) == 1:
            return first_stage_valid_predicts[0]
        
        if not first_stage_valid_predicts:
            return None
        
        original_choices = {choice_dict[idx]:idx for idx in first_stage_valid_predicts}
        renumbered_choices = {str(new_index+1):choice_dict[original_index] for new_index, original_index in enumerate(sorted(first_stage_valid_predicts))}
        
        # 2차 추론 수행
        second_stage_predicts = self._second_stage_inference(question_data, renumbered_choices)
        
        # 2차 추론 결과 중 예측 번호 유효성 검사 및 예측 번호 수정
        second_stage_valid_predicts = [idx for idx in second_stage_predicts if idx in renumbered_choices]

        
        if not second_stage_valid_predicts:
            return Counter(first_stage_valid_predicts).most_common(1)[0][0]
        
        most_common = Counter(second_stage_valid_predicts).most_common()
        
        max_votes = most_common[0][1]
        tied_idxs = [idx for idx, votes in most_common if votes == max_votes]
        
        if len(tied_idxs) == 1:
            return original_choices[renumbered_choices[tied_idxs[0]]]



        # 2차 추론 결과가 최고 득표가 동점인 경우
        third_stage_predicts = self._third_stage_inference(question_data, [renumbered_choices[idx] for idx in tied_idxs])
        
        # 3차 추론 결과 중 유효한 예측 번호 추출
        valid_third_stage_predicts = [idx for idx in third_stage_predicts if idx in tied_idxs]
        
        if not valid_third_stage_predicts:
            return original_choices[renumbered_choices[tied_idxs[0]]]
        
        max_votes_predict = Counter(valid_third_stage_predicts).most_common(1)[0][0]
        return original_choices[renumbered_choices[max_votes_predict]]
        
        
        
        
        

