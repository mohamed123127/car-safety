import json
import sys

try:
    from fog.model_inference import load_models, infer_image_path
except ImportError:
    from model_inference import load_models, infer_image_path


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m fog.test_image /path/to/image.jpg")
        raise SystemExit(2)

    models = load_models()
    result = infer_image_path(sys.argv[1], models)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
