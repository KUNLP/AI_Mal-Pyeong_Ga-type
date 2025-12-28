from collections import Counter
from typing import Dict, Any
import re
import torch
import random
import numpy

# 시스템 프롬프트 정의
SYSTEM_PROMPT = (
    "너는 한국어 문화 질의응답 경진대회에 참가하는, 한국문화에 대한 전문적인 지식을 갖춘 인공지능 언어모델이다. "
    "너의 임무는 사용자가 제시한 다양한 정보와 질문을 바탕으로, "
    "한국의 문화 지식, 문화 실행, 문화 관점에서 전통문화, 역사, 속담, 사회, 가치관, 과학기술 등 다양한 분야에 대해 단답문 형식으로 정확하고 간결하게 응답하는 것이다.\n"
    "모든 응답은 지문에 포함된 정보 또는 일반적으로 검증된 지식을 기반으로 해야 하며, 추론이나 생성적 상상은 최소화하라.\n"
    "응답은 반드시 주어진 형식 지침에 따르도록 하며, 예시를 참고하여 형식 오류 없이 출력하라.\n"
    "나이, 날짜, 단위를 포함하는 경우, 자세하게 주로 사용하는 단위를 붙여서 출력하라.\n"
)
INSTRUCTION = (
    "문제 유형에 따라 아래의 지침을 따르시오:\n\n"
    "1. [단답형 문제] 질문에 요지에 맞는 최종 정답은 가장 명확한 1개의 단어나 구(2단어 이내)를 생성하시오. 문장 형식으로 답하지 마시오.\n"
    "예: 이소연\n\n"
    "질문 요지에 여러 정답이 있을 경우 ','로 구분하시오.\n"
    "최종 정답은 반드시 질문에 맞는 정확한 답변을 생성 해야 하고 추가로 뒤에 ()와 같은 기호를 사용하지 않고 출력하라.\n"
    "최종 정답이 띄어쓰기로 구분되어 있을 경우, 띄어쓰기를 하지 않고 붙여서 출력하라.\n"
    "※ 오답 방지를 위해 보기 주제어 또는 형식이 지문에 있으면 반드시 활용하시오."
)
FEW_SHOT_EXAMPLES = [
    {
        "category": "문화 지식",
        "domain": "과학기술",
        "topic": "우주비행사",
        "question": "한국 최초의 우주비행사는 누구인가요?",
        "answer": "이소연"
    },
    {
        "category": "문화 지식",
        "domain": "예술",
        "topic": "상감기법",
        "question": "고려청자의 대표적인 기법 중 하나로, 그릇 표면에 무늬를 새긴 후 다른 색의 흙으로 메워 넣는 기법은 무엇인가요?",
        "answer": "상감기법"
    },
    {
        "category": "문화 지식",
        "domain": "과학기술",
        "topic": "개인정보보호위원회",
        "question": "주로 개인정보 침해와 관련하여 감독하고 대응하는 한국의 정부 부처는 어디인가요?",
        "answer": "개인정보보호위원회"
    },
    {
        "category": "문화 관점",
        "domain": "예술",
        "topic": "가면극",
        "question": "중국의 전통 가면극은 '변검'이라고 부릅니다. 한국의 전통 가면극은 무엇인가요?",
        "answer": "탈춤"
    }
]

SYSTEM_PROMPT_LIST = (
    "너는 한국어 문화 질의응답 경진대회에 참가하는, 한국문화에 대한 전문적인 지식을 갖춘 인공지능 언어모델이다. "
    "너의 임무는 사용자가 제시한 다양한 정보와 질문을 바탕으로, "
    "한국의 문화 지식, 문화 실행, 문화 관점에서 전통문화, 역사, 사회, 가치관, 과학기술 등 다양한 분야에 대해 설명문 형식으로 정확하고 문제를 해결 할 수 있도록 응답하는 것이다.\n"
    "모든 응답은 지문에 포함된 정보 또는 일반적으로 검증된 지식을 기반으로 해야 하며, 추론이나 생성적 상상은 최소화하라.\n"
    "응답은 반드시 주어진 형식 지침에 따르도록 하며, 예시를 참고하여 형식 오류 없이 출력하라.\n"
)
INSTRUCTION_LIST = (
    "다음은 보기 항목들을 주어진 맥락에 따라 올바른 순서로 배열하거나 나열하는 문제이다.\n\n"
    "다음의 절차를 따라 사고를 전개하시오:\n"
    " - 먼저 질문의 핵심 주제를 파악하시오.\n"
    " - 보기 항목 하나하나의 의미를 해석하고, 각 항목이 어떤 사건, 행위, 절차, 개념 또는 장소를 나타내는지 분석하시오.\n"
    " - 각 보기 항목들 간의 관계를 비교하여, 한국 문화에 맞는 시간의 흐름, 절차의 순서, 공간의 이동, 논리적 전개 등 어떤 기준으로 정렬해야 하는지 판단하시오.\n"
    " - 왜 그런 순서가 되어야 하는지를 구체적인 이유와 함께 설명하시오. 단순 나열이 아닌 추론적 사고를 보여야 한다.\n"
    " - 마지막 줄에는 반드시 기호를 '-'로 연결하여 정답을 나열하시오. 이때 설명문과 정답 사이에는 '\t' 문자를 사용하시오.\n"
    " - 반드시 설명과 정답의 순서가 일치해야 한다.\n"
    "출력 예시:\n"
    "설명문 ... \t ㄴ-ㄱ-ㄷ-ㄹ\n\n"
    "※ 주의: 설명 없이 기호만 나열하지 마시오. 반드시 충분한 추론 설명 후에 기호를 출력해야 한다."
)

def extract_question_and_choices(question_raw):
    """
    질문 문자열에서 본문과 기호를 분리하여 반환합니다.
    """
    # 기호(ㄱ~ㅎ)로 시작하는 기호 패턴을 찾음 
    m = re.search(r'([ㄱ-ㅎ][\s\S]*)', question_raw)
    if m:
        idx = m.start()
        q = question_raw[:idx].strip()
        choices_str = question_raw[idx:].strip()
        return q, choices_str
    else:
        return question_raw.strip(), ""

def extract_final_answer(text):
    """
    답변 텍스트에서 첫 번째 줄만 추출
    """
    if not isinstance(text, str):
        return text
    return text.strip().split('\n')[0]

def postprocess_answer(answer):
    """
    ,, /, '또는', '혹은' 등으로 복수 정답이 들어간 경우 첫 번째 답만 남김.
    """
    if not isinstance(answer, str):
        return answer

    # 괄호와 괄호 안의 내용 제거
    answer = re.sub(r'\([^)]*\)', '', answer)
    
    for sep in ["/", " 또는 ", " 혹은 "]: 
        answer = answer.split(sep)[0]
    
    # 따옴표 제거 (이스케이프된 따옴표 포함)
    answer = answer.strip()
    # 이스케이프된 따옴표 처리
    if answer.startswith('\\"') and answer.endswith('\\"'):
        answer = answer[2:-2]
    elif answer.startswith('"') and answer.endswith('"'):
        answer = answer[1:-1]
    
    return answer.strip()

def correct_number_units(answer, question):
    if not isinstance(answer, str) or not isinstance(question, str):
        return answer

    # 숫자만 있는 응답이고, 이미 단위가 포함되지 않은 경우에만 보정
    if re.match(r'^\d+$', answer.strip()) and not any(unit in answer for unit in ['년', '월', '세', '원']):
        number = answer.strip()

        # 단위 우선순위 설정
        priority_order = ['월', '년', '세', '원']

        # 키워드 기반 조건
        keyword_rules = {
            '년': ['년', '연도', '세기', '기원전', '기원후', '서기', '년도', '년간'],
            '월': ['월', '달', '개월', '월간'],
            '세': ['세', '살', '나이', '연령'],
            '원': ['원', '돈', '가격', '비용', '금액', '요금', '수수료']
        }

        # 정규표현식 기반 조건
        pattern_rules = {
            '월': [r'몇\s*월', r'월\s*에', r'월\s*(이|을|로)'],
            '년': [r'몇\s*년', r'년\s*(에|이|을)', r'년도'],
            '세': [r'몇\s*세', r'세\s*에', r'나\s*이'],
            '원': [r'몇\s*원', r'원\s*(에|이|을|로)', r'가격', r'비용', r'금액']
        }

        def find_units_by_keywords():
            return [unit for unit, keywords in keyword_rules.items() if any(k in question for k in keywords)]

        def find_units_by_patterns():
            return [unit for unit, patterns in pattern_rules.items() if any(re.search(p, question) for p in patterns)]

        # 1. 키워드 기반 후보
        keyword_units = find_units_by_keywords()
        # 2. 패턴 기반 후보
        pattern_units = find_units_by_patterns()
        # 3. 병합
        combined_units = keyword_units + pattern_units

        for unit in priority_order:
            if unit in combined_units:
                return f"{number}{unit}"

    return answer


def extract_final_array_answer(text):
    if not isinstance(text, str):
        return text
    
    # 1. 탭 분리 후 패턴 추출
    if '\t' in text:
        parts = text.split('\t')
        if len(parts) >= 2:
            last_part = parts[-1].strip()
            m = re.search(r'[ㄱ-ㅎ](?:-[ㄱ-ㅎ])+', last_part)
            if m:
                return m.group(0)

    # 2. 마지막 줄에서 추출
    lines = text.strip().split('\n')
    for line in reversed(lines):
        m1 = re.search(r'[ㄱ-ㅎ](?:-[ㄱ-ㅎ])+', line.strip())
        if m1:
            return m1.group(0)
        # fallback: 띄어쓰기 기호 추출 (ㄱ ㄴ ㄷ ㄹ)
        m2 = re.findall(r'[ㄱ-ㅎ]', line.strip())
        if len(m2) > 1:
            return '-'.join(m2)
    
    return text.strip()

class ShortAnswerProcessor:
    """단답형 문제 처리기"""
    
    def __init__(self, model_handler):
        self.model_handler = model_handler
        seed = 6
        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    def _determine_final_answer(self, question, outputs, scores):
        counter = Counter(outputs)
        most_common = counter.most_common()

        if len(most_common) == 1 or most_common[0][1] == 5:
            # 3,5개 모두 동일
            final_answer = most_common[0][0]
        else:
            # sequences_scores를 softmax로 확률화
            probs = torch.softmax(scores, dim=0)
            probs_np = probs.cpu().numpy()
            avg_prob = probs_np.mean()

            # 평균 이상인 후보만 남김
            filtered = [(outputs[i], float(probs[i])) for i in range(len(outputs)) if probs[i] >= avg_prob]
            filtered_candidates = [cand for cand, prob in filtered]

            # 평균 이상 후보들이 모두 같으면 바로 사용
            if len(set(filtered_candidates)) == 1:
                final_answer = filtered_candidates[0]
            elif len(filtered_candidates) == 1:
                final_answer = filtered_candidates[0]
            else:
                # 평균 이상 후보들로 재추론 (질문을 다시 제시)
                candidates_str = ', '.join(['"' + cand + '"' for cand in filtered_candidates])
                prompt = f"질문: {question}\n후보 정답: {candidates_str}\n위 후보들 중에서 질문에 가장 적합한 정답을 반드시 하나만 골라서 출력하세요. 여러 개를 나열하지 마세요.\n정답:"
                device = f"cuda:{self.model_handler.device}" if self.model_handler.device >= 0 else "cpu"
                input_ids = self.model_handler.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
                output = self.model_handler.generate(
                    input_ids,
                    max_new_tokens=16,
                    eos_token_id=self.model_handler.tokenizer.eos_token_id,
                    pad_token_id=self.model_handler.tokenizer.eos_token_id,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    stop_strings=["<|endofturn|>", "<|stop|>"],
                    tokenizer=self.model_handler.tokenizer
                )
                raw_output = self.model_handler.tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
                final_answer = extract_final_answer(raw_output)
                final_answer = correct_number_units(final_answer, question)
                final_answer = postprocess_answer(final_answer)
                # 재추론 결과가 후보와 정확히 일치하는지 확인
                if final_answer not in filtered_candidates:
                    # 쉼표가 없는 후보가 있는지 확인하고 우선 선택
                    no_comma_candidates = [
                        cand for cand in filtered_candidates
                        if ',' not in cand
                    ]
                    
                    if no_comma_candidates:
                        # 쉼표가 없는 후보들 중에서 score가 가장 높은 것을 선택
                        no_comma_candidates_with_scores = [
                            (cand, score) for cand, score in filtered
                            if ',' not in cand
                        ]
                        best_no_comma_candidate = max(no_comma_candidates_with_scores, key=lambda x: x[1])
                        final_answer = best_no_comma_candidate[0]
                    else:
                        # 후보가 2개 이상이고, 부분적으로 겹치거나 포함관계일 때
                        if len(filtered_candidates) > 1:
                            candidates_str = ', '.join(['"' + cand + '"' for cand in filtered_candidates])
                            prompt = (
                                f"질문: {question}\n"
                                f"후보 정답: {candidates_str}\n"
                                "위 후보들 중에서 질문에 가장 적합한 정답을 반드시 하나만 골라서 출력하세요. 여러 개를 나열하지 마세요.\n"
                                "정답:"
                            )
                            device = f"cuda:{self.model_handler.device}" if self.model_handler.device >= 0 else "cpu"
                            input_ids = self.model_handler.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
                            output = self.model_handler.generate(
                                input_ids,
                                max_new_tokens=16,
                                eos_token_id=self.model_handler.tokenizer.eos_token_id,
                                pad_token_id=self.model_handler.tokenizer.eos_token_id,
                                do_sample=False,
                                num_beams=1,
                                num_return_sequences=1
                            )
                            raw_output = self.model_handler.tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
                            final_answer = extract_final_answer(raw_output)
                            final_answer = correct_number_units(final_answer, question)
                            final_answer = postprocess_answer(final_answer)
                        else:
                            final_answer = filtered_candidates[0]
        return final_answer
        
    
    def process_question(self, question_data: Dict[str, Any]) -> str:
        question = question_data['input']['question']
        category = question_data['input']['category']
        domain = question_data['input']['domain']
        topic_keyword = question_data['input']['topic_keyword']
        
        is_ordering_question = "배열" in question or "나열" in question
        
        kwargs = {
            "max_new_tokens": 16,
            "repetition_penalty": 1.05,
            "do_sample": True,
            "num_beams": 5,
            "num_return_sequences": 5,
            "output_scores": True,
            "return_dict_in_generate": True
        }
        
        
        # 문제 유형이 배열하거나 나열하는 문제의 경우
        if is_ordering_question: 
            kwargs["max_new_tokens"] = 2048
            kwargs["do_sample"] = False
            kwargs["num_beams"] = 1
            kwargs["num_return_sequences"] = 1
            
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_LIST},
                {"role": "user", "content": INSTRUCTION_LIST}
            ]
                
            question, choices_str = extract_question_and_choices(question)
            user_final = f"# 유형: {category}\n# 세부 영역: {domain}\n# 주제어: {topic_keyword}\n# 질문: {question}\n선택지: {choices_str}\n# 답변:"
            messages.append({"role": "user", "content": user_final})

        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": INSTRUCTION}
            ]
            for example in FEW_SHOT_EXAMPLES:
                user_content = f"# 유형: {example['category']}\n# 세부 영역: {example['domain']}\n# 주제어: {example['topic']}\n# 질문: {example['question']}\n# 답변:"
                messages.append({"role": "user", "content": user_content})
                messages.append({"role": "assistant", "content": example['answer']})
            messages.append({"role": "user", "content": f"# 유형: {category}\n# 세부 영역: {domain}\n# 주제어: {topic_keyword}\n# 질문: {question}\n# 답변:"})
        
        # 모델에 입력
        prompt = self.model_handler.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        device = f"cuda:{self.model_handler.device}" if self.model_handler.device >= 0 else "cpu"
        responses = self.model_handler.generate(prompt[0].to(device).unsqueeze(0), **kwargs)
        
        # 출력 결과 저장 및 후처리
        outputs = []
        for idx, response in enumerate(responses.sequences):
            output = self.model_handler.tokenizer.decode(response[prompt.shape[1]:], skip_special_tokens=True)
            if is_ordering_question:
                outputs.append(output)
            else:
                final_answer = extract_final_answer(output)
                final_answer = correct_number_units(final_answer, question)
                processed_answer = postprocess_answer(final_answer)
                outputs.append(processed_answer)
           
        
        if is_ordering_question:
            final_answer = extract_final_array_answer(outputs[0])
        else:
            final_answer = self._determine_final_answer(question, outputs, responses.sequences_scores)
              
        return final_answer
        