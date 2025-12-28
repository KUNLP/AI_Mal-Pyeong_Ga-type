import random, torch
from typing import Dict, Any
import numpy as np


# 통합 System + Task + Few-shot 예시 프롬프트
SYSTEM_PROMPT = (
    "너는 한국문화에 대한 전문적인 지식을 갖춘 인공지능 언어모델이다. "
    "너의 임무는 사용자가 제시한 다양한 정보와 질문을 바탕으로, "
    "한국의 전통문화, 역사, 사회, 가치관, 과학기술 등 다양한 분야에 대해 설명문 형식으로 응답하는 것이다.\n"
    "문화 지식은 참과 거짓을 판단할 수 있는 ‘명제적 지식’, 문화 실행은 직접 체험을 통해 알게 되는 ‘경험’, "
    "문화 관점은 다른 문화와 비교하여 이해하는 ‘상호문화적 관점’으로 구분되며, 평가에서는 이러한 요소에 대한 이해력을 측정한다.\n"
    "한국의 지식을 구체적으로 설명하고, 한국의 특성을 반영하는 것이 중요하다.\n\n"
    "답변은 다음 조건을 충족해야 한다:\n"
    "- 반드시 500자 내외의 자연스러운 현대 한국어 문장으로 구성한다.\n"
    "- -합니다 체가 아닌 -한다 체를 사용한다.\n"
    "- 문장은 육하원칙(누가, 언제, 어디서, 무엇을, 왜, 어떻게)에 따라 명확하고 완결된 문장 구조를 사용해야 한다."
)

# Few-shot 예시
FEW_SHOT_EXAMPLES = [
    {
        "category": "문화 지식",
        "domain": "과학기술",
        "topic": "누리호",
        "question": "누리호에 대한 정보와 그 의의에 관해 설명해 보세요.",
        "answer": "누리호는 한국항공우주연구원에서 개발한 국내 최초의 실용위성급 위성발사체로서, 이는 우리나라가 독자적으로 개발한 첫 번째 실용급 위성발사체라는 점에서 큰 의미를 가진다. 누리호는 단순히 외국 기술에 의존하지 않고, 우리나라 기술진의 힘으로 설계부터 시작하여 제작, 시험, 그리고 최종 발사 운용에 이르기까지 모든 과정을 독자적으로 수행한 발사체이다. 특히, 누리호의 개발과 발사는 단발성이 아닌 단계적으로 진행되었으며, 1호기는 2021년도에 성공적으로 발사되었고, 이후 2호기는 2022년도에, 마지막으로 3호기는 2023년도에 각각 발사되었다. 이로써 한국은 실용급 위성 발사체를 자국 기술로 운영할 수 있는 국가로 자리매김하게 되었다."
    },
    {
        "category": "문화 지식",
        "domain": "사회",
        "topic": "행정구역",
        "question": "대한민국의 행정구역 체계를 서술하세요.",
        "answer": "대한민국의 행정구역은 여러 종류의 지역 단위로 나뉘어 구성되어 있으며, 먼저 특별시와 광역시부터 살펴볼 수 있다. 특별시로는 수도인 서울특별시가 있으며, 광역시에는 인천광역시, 부산광역시, 대전광역시, 광주광역시, 대구광역시, 울산광역시 등이 포함된다. 이 외에도 대한민국은 일반 도 단위로 6개의 도를 두고 있는데, 그 이름은 경기도, 충청북도, 충청남도, 전라남도, 경상북도, 경상남도로 구성되어 있다. 특별한 자치권을 부여받은 도인 특별자치도로는 제주특별자치도, 전북특별자치도, 강원특별자치도가 있다. 마지막으로 특별자치시로는 세종특별자치시가 존재한다."
    },
    {
        "category": "문화 관점",
        "domain": "사회",
        "topic": "국민건강보험제도",
        "question": "한국의 국민건강보험제도와 미국의 의료보험제도의 차이점을 서술하세요.",
        "answer": "한국의 국민건강보험제도와 미국의 의료보험제도는 가장 큰 차이는 정부의 개입 정도에 있다. 한국은 정부가 국민건강보험공단을 통해 의료비 전반을 통제하고 의료수가부터 비급여 항목까지 대부분의 의료 서비스를 국가 주도로 관리하는 체계이다. 반면에 미국은 연방정부와 주정부가 일부 저소득층이나 특정 질병이 있는 사람들을 위한 제도를 운영하긴 하지만 대부분의 국민은 직장을 통해 민간 의료보험에 가입하거나 개인적으로 보험을 구매해야 한다. 또한 한국은 정부가 의료비와 약값까지 통제하며 전체적으로 의료비 부담이 낮지만 미국은 보험료나 진료비가 매우 높다."
    },
    {
        "category": "문화 지식",
        "domain": "가치관",
        "topic": "미신",
        "question": "한국에서는 시험을 보기 전 엿을 먹으면 어떤 일이 일어난다고 생각하나요?",
        "answer": '한국에서는 시험을 보기 전 엿을 먹으면 시험에 "착 달라붙는다"고 생각하는 것이다. 이는 시험 관련 미신 중 하나이다. 엿의 끈적끈적한 특성이 시험 문제에 학생의 답안이 잘 달라붙는다는 의미로 해석되는 것이다. 이러한 미신은 한국 사회에서 시험이 갖는 중요성과 연관이 있다. 시험을 잘 보아야 한다는 심리적 압박감이 크기 때문에 학생들과 어른들 모두 이러한 미신을 믿게 되는 것이다. 특히 대학 입시나 중요한 자격 시험을 앞두고 이러한 미신이 더욱 강하게 작용하는 경향이 있다. 엿과 같이 끈적이는 음식은 시험 문제와 답이 잘 달라붙기를 바라는 심리적 욕구를 반영한다. 이런 미신은 단순한 미신을 넘어 심리적 안정감과 자신감을 주는 역할을 하기도 한다. 불확실한 미래와 결과 앞에서 작은 행동이라도 통제감을 주기 때문이다.'
    },
    {
        "category": "문화 지식",
        "domain": "일상생활",
        "topic": "인사법",
        "question": "한국에서 나이가 많은 사람에게 인사할 때 일반적으로 사용하는 몸짓과 예절적 의미를 설명하세요.",
        "answer": "한국에서는 나이가 많은 사람에게 인사할 때 고개를 숙이거나 허리를 굽혀 절하는 몸짓을 자주 사용한다. 가벼운 목례부터 깊은 큰절까지 상황과 관계의 정도에 따라 다양한 형태가 있으며, 이는 상대방에 대한 존경과 겸손을 표현하는 행위로 여겨진다. 특히 설날이나 추석 같은 명절에는 손을 가지런히 모아 큰절을 올리는 것이 일반적이며, 일상에서는 두 손을 모아 30도 정도 고개를 숙이는 목례가 자주 쓰인다. 이런 몸짓은 유교 문화에 뿌리를 둔 전통 예절에서 비롯된 것으로, 공동체 내에서 연장자를 공경하고 질서를 유지하려는 사회적 규범을 반영한다. 또한 인사 시 말투 역시 공손한 존댓말을 사용하여 상대방의 지위를 인정하고 배려하는 태도를 나타낸다."
    }
]

class DescriptiveProcessor:
    """서술형 문제 처리기"""
    
    def __init__(self, model_handler):
        self.model_handler = model_handler
        
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            
        

    def process_question(self, question_data: Dict[str, Any]) -> str:
        question = question_data['input']['question']
        category = question_data['input']['category']
        domain = question_data['input']['domain']
        topic_keyword = question_data['input']['topic_keyword']
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        for shot in FEW_SHOT_EXAMPLES:
            if not shot['question'].strip() == question.strip():
                user_content = f"# 유형: {shot['category']}\n# 세부 영역: {shot['domain']}\n# 주제어: {shot['topic']}\n# 질문: {shot['question']}\n# 답변:"
                messages.append({"role": "user", "content": user_content})
                messages.append({"role": "assistant", "content": shot['answer']})
        
        user_final = f"# 유형: {category}\n# 세부 영역: {domain}\n# 주제어: {topic_keyword}\n# 질문: {question}\n# 답변:"
        messages.append({"role": "user", "content": user_final})
        prompt = self.model_handler.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            skip_reasoning=True
        )
        
        outputs = self.model_handler.model.generate(
            prompt.to(self.model_handler.device),
            max_new_tokens=512,
            stop_strings=["<|endofturn|>", "<|stop|>"],
            tokenizer=self.model_handler.tokenizer,
            repetition_penalty=1.05,
            temperature=0.5,
            top_p=0.6,
            # top_k=20,
            min_p=0.0,
            do_sample=True,
            num_return_sequences=1,
            return_dict_in_generate=True,
            output_scores=True
        )
        
        output_texts = []
        for output in outputs.sequences:
            output_text = self.model_handler.tokenizer.decode(output[prompt.shape[-1]:], skip_special_tokens=True).strip()
            output_text = output_text.replace("\n", " ")
            # 출력에서 "답변: " 접두어 제거
            if output_text.startswith("답변: "):
                output_text = output_text[4:]
            elif output_text.startswith("답변:"):
                output_text = output_text[3:]
            output_texts.append(output_text)
        
        return output_texts[0]