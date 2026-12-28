from pathlib import Path
import time
from ollama import chat, generate
from PIL import Image, ImageDraw

MODELS = [
    "gemma3:4b",
    "qwen2.5vl:3b",
]

RESULTS_DIR = Path("results")
IMAGE_PATH = Path("assets/security_banner.png")

def create_test_image(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        img = Image.new("RGB", (640, 360), color=(18, 38, 32))
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 30, 610, 330], outline=(52, 211, 153), width=4)
        draw.ellipse([480, 70, 560, 150], fill=(239, 68, 68))
        draw.text((60, 100), "CYBERSECURITY LAB 6", fill=(255, 255, 255))
        draw.text((60, 155), "Local LLM Benchmark", fill=(167, 243, 208))
        img.save(path)
    return str(path)

def test_chatbot(model_name: str) -> str:
    start_time = time.perf_counter()
    dialog = [
        {"role": "user", "content": "Що таке фішинг у кібербезпеці? Поясни двома реченнями."},
    ]
    resp1 = chat(model=model_name, messages=dialog)
    ans1 = resp1.message.content
    dialog.append({"role": "assistant", "content": ans1})

    dialog.append({"role": "user", "content": "Як користувачу розпізнати фішинговий лист?"})
    resp2 = chat(model=model_name, messages=dialog)
    ans2 = resp2.message.content
    elapsed = time.perf_counter() - start_time

    return (
        f"=== 4a. ЧАТ-БОТ (Час: {elapsed:.2f} с) ===\n"
        f"Запит 1: {dialog[0]['content']}\nВідповідь 1:\n{ans1}\n\n"
        f"Запит 2: {dialog[2]['content']}\nВідповідь 2:\n{ans2}\n"
    )

def test_text_generation(model_name: str) -> str:
    start_time = time.perf_counter()
    prompt = "Назви 3 базові правила створення надійного пароля."
    resp = generate(model=model_name, prompt=prompt)
    elapsed = time.perf_counter() - start_time

    return (
        f"=== 4b. ГЕНЕРАЦІЯ ТЕКСТУ (Час: {elapsed:.2f} с) ===\n"
        f"Промпт: {prompt}\nВідповідь:\n{resp.response}\n"
    )

def test_multimodal(model_name: str, img_path: str) -> str:
    start_time = time.perf_counter()
    prompt = "Опиши це зображення: який текст на ньому написано, які є фігури та кольори?"
    resp = chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [img_path],
            }
        ],
    )
    elapsed = time.perf_counter() - start_time

    return (
        f"=== 4c. МУЛЬТИМОДАЛЬНІ ДАНІ (Час: {elapsed:.2f} с) ===\n"
        f"Файл: {img_path}\nПромпт: {prompt}\nВідповідь:\n{resp.message.content}\n"
    )

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    img_path = create_test_image(IMAGE_PATH)

    for model_name in MODELS:
        print(f"Виконується тестування моделі: {model_name}...")
        total_start = time.perf_counter()

        report_text = "\n".join([
            f"ЗВІТ ТЕСТУВАННЯ МОДЕЛІ: {model_name}\n" + "=" * 50,
            test_chatbot(model_name),
            test_text_generation(model_name),
            test_multimodal(model_name, img_path),
            f"ЗАГАЛЬНИЙ ЧАС РОБОТИ: {time.perf_counter() - total_start:.2f} с\n",
        ])

        safe_name = model_name.replace(":", "_")
        out_file = RESULTS_DIR / f"result_{safe_name}.txt"
        out_file.write_text(report_text, encoding="utf-8")
        print(f"Успішно збережено: {out_file}")

if __name__ == "__main__":
    main()

