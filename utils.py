import json, re
import argparse
from typing import Dict, List, Any, Optional

def load_data(file_path: str) -> Optional[List[Dict[str, Any]]]:
    """
    file_path의 .json 파일을 로드
    
    Args:
        file_path: JSON 파일 경로
        
    Returns:
        List[Dict[str, Any]]: JSON 파일의 내용
        None: 파일 로드 실패 시
    """
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        print(f"파일 로드 성공: {file_path}")
        print(f"데이터 개수: {len(data)}")
        return data
    except FileNotFoundError:
        print(f"파일을 찾을 수 없습니다: {file_path}")
        return None
    except Exception as e:
        print(f"오류 발생: {e}")
        return None 


def parse_arguments():
    """명령행 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="한국 문화 QA 데이터셋 처리 스크립트")
    parser.add_argument(
        "-i",
        "--input",
        default="./data/inputs/korean_culture_qa_V1.0_dev+.json",
        help="입력 JSON 파일 경로",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="./data/outputs/predicts.json",
        help="출력 JSON 파일 경로",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="모델이 실행될 디바이스 인덱스 (CPU는 -1)",
    )
    return parser.parse_args() 
    