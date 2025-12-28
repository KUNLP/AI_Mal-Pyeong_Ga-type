#!/usr/bin/env python3
"""
한국 문화 QA 데이터셋 처리 메인 스크립트

이 스크립트는 한국 문화 QA 데이터셋을 로드하고,
문제 타입별로 적절한 처리기를 사용하여 모델로 처리한 후
결과를 분석하고 저장합니다.
"""

import json
import time
from model_handler import ModelHandler
from utils import load_data, parse_arguments
from processors import ShortAnswerProcessor, MultipleChoiceProcessor, DescriptiveProcessor


def main():
    args = parse_arguments()

    data = load_data(args.input)

    model_handler = ModelHandler(
        model_path="GYJeong/Midm-2.0-Base-Instruct-KorQA",
        device=args.device,
    )

    short_answer_processor = ShortAnswerProcessor(model_handler)
    multiple_choice_processor = MultipleChoiceProcessor(model_handler)
    descriptive_processor = DescriptiveProcessor(model_handler)

    print("=" * 80)
    print("한국 문화 QA 데이터셋 처리 시작")
    print("=" * 80)
    print(f"입력 파일: {args.input}")
    print(f"출력 파일: {args.output}")
    print(f"device: {args.device}")

    results = []
    total_start_time = time.time()

    for idx, question_data in enumerate(data, 1):
        question_type = question_data['input']['question_type']
        question = question_data['input']['question']

        print(f"\n[{idx}/{len(data)}] ID: {question_data['id']} | 문제 유형: {question_type}")
        print("-" * 60)
        print(f"질문: {question}")

        start_time = time.time()

        if question_type == '선다형':
            result = multiple_choice_processor.process_question(question_data)
            question_data['output'] = {'answer': result}
        elif question_type == '단답형':
            result = short_answer_processor.process_question(question_data)
            question_data['output'] = {'answer': result}
        elif question_type == '서술형':
            result = descriptive_processor.process_question(question_data)
            question_data['output'] = {'answer': result}
        else:
            print(f"지원하지 않는 문제 타입: {question_type}", flush=True)
            question_data['output'] = {'answer': ''}
            continue

        end_time = time.time()
        processing_time = end_time - start_time

        print(f"답변: {result}")
        print(f"처리 시간: {processing_time:.2f}초")
        print("-" * 60)

        results.append(question_data)

    total_end_time = time.time()
    total_processing_time = total_end_time - total_start_time

    print(f"\n처리 완료: 총 {len(data)}개 문제")
    print(f"총 처리 시간: {total_processing_time:.2f}초")
    print("=" * 80)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
    