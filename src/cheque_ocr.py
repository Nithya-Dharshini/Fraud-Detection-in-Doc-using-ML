"""Extract text from a cheque image with PaddleOCR.

Usage: python src/cheque_ocr.py path/to/cheque.jpg
"""
import argparse

from paddleocr import PaddleOCR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="path to a cheque image")
    args = parser.parse_args()

    result = PaddleOCR(lang="en").ocr(args.image)
    for _box, (text, score) in result[0] or []:
        print(f"{score:.2f}  {text}")


if __name__ == "__main__":
    main()
