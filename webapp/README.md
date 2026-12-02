# CarPartSeg - вебзастосунок сегментації деталей автомобіля

П'ять екранів:

1. Дані - набір Carparts-Seg (кількість екземплярів за класами, перевірка перетину вибірок) і перевірка формату YOLO-seg для власного ZIP або демонстраційного мінінабору. Завантаження в хмарне сховище не реалізовано.
2. Налаштування - модель (YOLOv8n/11n/26n), freeze 0/6/10, епохи, patience, batch, imgsz. Формує комірку Python, команду CLI, блокнот для Colab і локальну чергу. Навчання з цього екрана не запускається.
3. Навчання і статистика - відтворює журнал `results.csv` (поточна епоха, криві втрат і mAP50-95(M), найкраща епоха, рання зупинка). Живий потік навчання не реалізовано.
4. Результати - вибір найкращої конфігурації за val mAP50-95(M), зведені криві, таблиці val/test, матриця помилок, порівняння запусків, бутстреп і поправки Голма та Бенджаміні-Гохберга. Працює з таблицями в `sample_data/`.
5. Використання моделі - завантаження `best.pt` і сегментація фото. Програмний інтерфейс не розгорнуто.

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # за бажанням, CPU
pip install -r requirements.txt
streamlit run app.py
```

Адреса: http://localhost:8501. Пряме посилання на екран: `http://localhost:8501/?screen=4`.

## Дані

Каталог `sample_data/` зібрано скриптом `build_sample_data.py` з артефактів дослідження:

- `runs/<run>/results.csv`, `args.yaml`, `confusion_matrix_normalized.png` - дев'ять запусків;
- `runs/yolo26n_freeze0/weights/best.pt` - ваги найкращої моделі (ваги інших запусків не додано);
- `analysis/` - таблиці модуля аналізу (тестові метрики, покласові mAP, ліва/права сторона, матриці помилок, бутстреп ΔF1, кількість класів, перевірка майже-дублікатів);
- `samples/` - чотири фото з тестової вибірки Carparts-Seg;
- `dataset_mini/` - 12 зображень з розміткою для перевірки формату.

Власні запуски можна підключити в боковій панелі: шлях до папки з підпапками `results.csv` і `args.yaml` або ZIP. Модель і freeze читаються з `args.yaml`. Якщо таблиць аналізу немає, відповідні блоки на екрані 4 не заповнюються.

Ваги інших запусків:

```bash
CARPARTSEG_WEIGHTS_DIR=/шлях/до/freeze-carparts streamlit run app.py
```

Шукається `<run>/weights/best.pt`.

Щоб зібрати `sample_data/` повторно, задайте локальні шляхи до запусків, таблиць і набору Carparts-Seg і виконайте `python build_sample_data.py`. Змінні середовища: `CARPARTSEG_RUNS_DIR`, `CARPARTSEG_TABLES_DIR`, `CARPARTSEG_TEST_IMAGES`, `CARPARTSEG_DATASET`.

## Обмеження

- З екрана 2 навчання не запускається: формується лише конфігурація, команда CLI і блокнот; черга локальна в сесії браузера.
- Екран 3 читає вже записаний `results.csv`, а не живе навчання.
- Програмний інтерфейс подано лише як проєкт формату запиту і відповіді.
- Хмарне сховище наборів і моделей не підключено.

## Скріни екранів

Набір Carparts-Seg

![Набір Carparts-Seg](screens/01_dani_carparts.png)

Зведені криві результатів

![Зведені криві результатів](screens/04a_rezultaty_zvedeni_kryvi.png)

Сегментація фото

![Сегментація фото](screens/05a_vykorystannia_modeli.png)

<details>
<summary>Більше знімків</summary>

<br>

Перевірка формату YOLO-seg

![Перевірка формату YOLO-seg](screens/01b_dani_perevirka_formatu.png)

Налаштування навчання

![Налаштування навчання](screens/02_nalashtuvannia.png)

Перебіг навчання за results.csv

![Перебіг навчання за results.csv](screens/03_navchannia_statystyka.png)

Таблиці метрик

![Таблиці метрик](screens/04b_rezultaty_tablytsi.png)

Матриця помилок

![Матриця помилок](screens/04c_rezultaty_matrytsia.png)

Порівняння запусків

![Порівняння запусків](screens/04d_rezultaty_porivniannia.png)

Бутстреп і поправки на множинність

![Бутстреп і поправки на множинність](screens/04e_rezultaty_statystyka.png)

Сегментація іншого фото

![Сегментація іншого фото](screens/05b_vykorystannia_modeli_pryklad3.png)

</details>
