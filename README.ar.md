<div dir="rtl" align="right">

<p align="center"><img src="assets/brand/product.svg" alt="Darkmatter" width="64" height="64"></p>

# Darkmatter

<p>
  <a href="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/PYTHON-3.12-3776ab?logo=python&logoColor=white">
  <img alt="PyTorch 2.15" src="https://img.shields.io/badge/PYTORCH-2.15-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Triton 3.9" src="https://img.shields.io/badge/TRITON-3.9-6ba539">
  <img alt="اختبارات: 57" src="https://img.shields.io/badge/TESTS-57-39c5cf">
  <img alt="الترخيص: MIT" src="https://img.shields.io/badge/LICENSE-MIT-2ea043">
</p>

[English](README.md) | **العربية**

نواتان GPU مدمجتان مكتوبتان بـ Triton: تطبيع RMSNorm، وانتباه على طريقة
FlashAttention-2. ومع كل نواة مرجعها المقروء الذي تُقاس عليه، ومجموعة اختبارات
تكافؤ تُلزم كل مسار مدمج بحدّ عددي معلن، وأداة قياس تقارن النوى بـ PyTorch
و`torch.compile` وJAX وPyTorch SDPA على المدخلات نفسها وعلى البطاقة نفسها.

المستودع موجَّه إلى من يكتب نوى Triton أو CUDA، وإلى من يحاول أن يعرف أين يذهب
زمن المحوّل فعلاً، وإلى من يريد أن يرى نواة مدمجة مُتحقَّقَةً منها لا مُدَّعاة.
وهو ليس إطار تدريب، ولا بيئة تشغيل نموذج، ولا محرك استدلال. ويحدد
 المدى بدقة.

## البدء السريع

من نسخة مستنسخة، باستخدام [uv](https://docs.astral.sh/uv/):

```sh
uv sync --python 3.12 --frozen --extra bench --group dev --no-group jax
.venv/bin/python -m pytest -q
```

تخرج هذه الأوامر بـ 50 اختبارًا ناجحًا و7 متخطّاة. المتخطّى هو اختبارات تكافؤ
JAX، لأن البيئة الافتراضية لا تضم مجموعة JAX الاختيارية. ولتشغيل المجموعة
الكاملة ومصفوفة القياس، ثبّت تلك المجموعة في بيئة منفصلة لتبقى البيئة
الافتراضية خفيفة:

```sh
UV_PROJECT_ENVIRONMENT=.venv-jax uv sync --python 3.12 --frozen --extra bench --group dev --group jax
.venv-jax/bin/python -m pytest -q
```

تخرج بـ 57 اختبارًا ناجحًا. ثم أعِد إنتاج جدول القياس:

```sh
.venv-jax/bin/python -m bench.matrix --repetitions 5 --output .benchmarks
```

يلزم GPU يدعم CUDA لاختبارات Triton ولكل قياس. أما اختبارات المعالج فتعمل في أي
جهاز. وهذه بيئة معالج صرفة تُبنى من حزمة المعالج، وهي نفس ما يثبّته CI:

```sh
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python torch==2.15.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python -e . --group dev
.venv-cpu/bin/python -m pytest -q -m "not gpu"
```

تخرج بـ 22 اختبارًا ناجحًا و35 مستبعدًا.

## النواتان

**RMSNorm** (`src/darkmatter/kernels/rmsnorm_triton.py`). برنامج Triton واحد لكل
صف. يُحمَّل الصف مرة واحدة إلى السجلات بدقة float32، ويُربَّع ويُجمع بـ `tl.sum`،
ثم يُضرب في `rsqrt(mean_square + eps)` وفي الوزن، ويُكتب مرة واحدة بنوع المدخل.
أما المرجع غير المدمج فيُنشئ `x.float()` و`x*x` ومتوسط الصف والمتجه المطبَّع
وحاصل الضرب، بينما تقرأ النواة الصف مرة وتكتبه مرة، فتصبح مقيَّدة بعرض الذاكرة
بحكم بنيتها.

**Attention** (`src/darkmatter/kernels/attention_triton.py`). برنامج واحد لكل
كتلة استعلامات وكل زوج (حزمة، رأس): 64 استعلامًا في الكتلة عندما يكون
`head_dim <= 64` و32 فوق ذلك، و32 مفتاحًا في كل تكرار. تتدفق المفاتيح والقيم
كتلًا بينما تحمل قيمة عظمى جارية ومقامًا جاريًا ومجمِّعًا بدقة float32 حالة
softmax المتصل، فلا تُكتب مصفوفة الدرجات ذات الحجم `seq x seq` في الذاكرة أبدًا.
ويُطبَّق التمويه السببي داخل كل كتلة مفاتيح، ثم يُقسم المجمِّع على المقام مرة
واحدة في النهاية.

## التحقق العددي

تُقارن كل نواة بمرجع مكتوب بدقة float32 يُقرأ ويُفهم، لا بنواة محسّنة أخرى.
يحسب `rmsnorm()` متوسط المربعات بدقة float32، ويطبّق `rsqrt(mean_square + eps)`،
ويضرب في الوزن ويعيد النوع الأصلي. ويُنشئ `attention_reference()` المصفوفة
`QK^T` بدقة float32، ويطبّق التمويه السببي، ويجري softmax بدقة float32، ثم يمزج
`V`. ويُتحقق من المرجعين مقابل تعريفهما في `tests/test_rmsnorm.py`
و`tests/test_attention_cpu.py`، ويُتحقق من كل مسار مدمج مقابلهما بـ
`torch.testing.assert_close` على الحد العنصري `atol + rtol * |expected|`:

| المسار | float32 | float16 | bfloat16 |
|---|---:|---:|---:|
| RMSNorm في Triton مقابل المرجع | 1e-5 | 2e-2 | 2e-2 |
| RMSNorm في `torch.compile` وJAX مقابل المرجع | 1e-5 | 2e-2 | 2e-2 |
| Attention في Triton مقابل المرجع ومقابل SDPA | 1e-5 | 2e-2 | 2e-2 |

تستخدم نواة الانتباه دقة IEEE في نوى المصفوفات عندما تكون المدخلات float32،
فيكون حد `1e-5` ذا معنى حقيقي هناك، لا مجرد حد يتحقق بتقريب TF32. والفحص نفسه
يجري داخل أداة القياس: يُقارن ناتج كل نداء موقوت بمرجع جديد في العملية نفسها،
فالتشغيل الذي يتجاوز الحد يفشل بدل أن يُبلّغ عن زمن. وفي المصفوفة المقيسة لم
يُبلّغ أي مسار عن عنصر واحد خارج حده.

تضم المجموعة 57 اختبارًا: 35 منها تحتاج CUDA، و7 من تلك تحتاج JAX أيضًا، و22
تعمل على المعالج وحده. وعلى البطاقة المذكورة أدناه تُخرج `pytest -q` نتيجة
57 ناجحًا، وبدون مجموعة JAX تُخرج 50 ناجحًا و7 متخطّاة، وتُخرج مهمة المعالج
22 ناجحًا و35 مستبعدًا، ويؤكد فحص التغطية أن هذه الـ22 تستورد وحدات النوى الثلاث
القابلة للتشغيل على المعالج. ويحمل
[`docs/verification.md`](docs/verification.md) جدول الحدود كاملًا، وتفصيل كل
ملف، وما لا تثبته المجموعة.

## القياس المقارن

بطاقة واحدة: NVIDIA GeForce RTX 4060 Laptop بسعة 8 GiB وقدرة 8.9، وبرنامج
التشغيل 620.73.04، وtorch 2.15.0+cu132، وTriton 3.9.0، وCUDA 13.2، وJAX 0.12.1.
عشر تكرارات تسخين، ثم ثانية واحدة من النداءات المتصلة لإخراج البطاقة من تردد
الخمول، ثم 100 تكرار موقوت لـ RMSNorm و50 للانتباه، وزوج أحداث CUDA
واحد لكل تكرار، والبذرة 0، وخمس إعادات لكل تهيئة في عمليات مستقلة. والرقم
المذكور هو وسيط وسائط الإعادات الخمس، والتباين هو مدى تلك الوسائط كنسبة مئوية
من الوسيط.

RMSNorm، وسيط زمن النواة بالمللي ثانية:

| الشكل | النوع | مرجع PyTorch | Triton | `torch.compile` | JAX `jit` |
|---|---|---:|---:|---:|---:|
| 4096 x 4096 | float16 | 3.596 | 0.322 | 0.332 | 0.504 |
| 4096 x 4096 | bfloat16 | 3.583 | 0.320 | 0.334 | 0.490 |
| 8192 x 4096 | float32 | 4.365 | 1.218 | 1.236 | 1.516 |

| الشكل | النوع | سببي | مرجع PyTorch | SDPA | Triton |
|---|---|---|---:|---:|---:|
| 4 x 16 x 1024 x 64 | float16 | لا | 9.230 | 0.623 | 0.623 |
| 4 x 16 x 1024 x 64 | float16 | نعم | 15.169 | 0.379 | 0.638 |
| 4 x 16 x 1024 x 64 | bfloat16 | لا | 9.194 | 0.622 | 0.629 |
| 2 x 8 x 2048 x 128 | float16 | لا | 10.299 | 1.238 | 1.544 |
| 2 x 8 x 2048 x 128 | float16 | نعم | 15.812 | 0.668 | 1.539 |

النتيجة محددة وتُقال بوضوح. وتُطابق نواة Triton ‏PyTorch SDPA ضمن 1 بالمئة في حالة
`head_dim = 64` غير السببية، بنوعي float16 وbfloat16، وتسبق RMSNorm غير المدمج
في PyTorch بنحو 11 ضعفًا. وتنتج `torch.compile` تطبيعًا مدمجًا لا يبعد أكثر من
8 بالمئة عن النواة المكتوبة يدويًا، وهذه هي المقارنة الصادقة لتطبيع بهذا الحجم.
ويأتي JAX/XLA أبطأ بنسبة 25 إلى 57 بالمئة على الأشكال نفسها. ويتأخر Triton عن
SDPA بـ1.7 ضعف في الحالة السببية عند `head_dim = 64`، وبـ25 بالمئة في حالة
`head_dim = 128` غير السببية، لأنه يطبّق التمويه داخل كل كتلة مفاتيح بدل تجاوز
الكتل الواقعة فوق القطر، ولأنه يعمل بمعاملات إطلاق افتراضية. النواة صحيحة في كل
الحالات، لكنها ليست محسّنة لمورّد بعينه. ويتراوح تباين التشغيلات بين 0.3 و23.3
بالمئة، و21 صفًا من أصل 27 تحت 3 بالمئة. وعملت البطاقة بتردد بين 2580
و2610 ميغاهرتز أثناء التوقيت، والتردد مسجَّل مع كل قياس، فالفروق الأصغر من
التباين ليست ترتيبًا.
ويضم [`docs/benchmarks.md`](docs/benchmarks.md) الجدول الكامل بكل تهيئة وتباين
التشغيلات وبيانات البيئة.

## التوثيق

| المستند | المحتوى |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | بنية النواة، وأحجام الكتل، وsoftmax المتصل، وما يحذفه الدمج، وطبقة القياس |
| [`docs/verification.md`](docs/verification.md) | دلالات المرجع، والحدود حسب النوع، وتفصيل الاختبارات الـ57، والأعداد المقيسة، وما لا يُثبت |
| [`docs/benchmarks.md`](docs/benchmarks.md) | المصفوفة المقيسة، والمنهج، والبيئة، وتباين التشغيلات، وأوامر إعادة الإنتاج |
| [`docs/ar/`](docs/ar/) | النسخ العربية من المستندات الأربعة، بالعناوين والحقائق والأرقام نفسها |

تخطيط المصدر:

```text
src/darkmatter/kernels/    المراجع ونوى Triton
src/darkmatter/bench.py    التوقيت وقياس الخطأ وتسجيل البيئة
bench/                     أدوات المقارنة ومصفوفة القياس
tests/                     اختبارات عقد المعالج واختبارات التكافؤ على CUDA
```

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="assets/brand/lockup-horizontal-light.svg"><img src="assets/brand/lockup-horizontal-dark.svg" alt="Sifr" width="240"></picture><br><sub><a href="https://sifr.is-a.dev/p/darkmatter/">Darkmatter</a> · part of <a href="https://sifr.is-a.dev">Sifr</a> · <a href="assets/brand/README.md">Brand assets</a></sub></p>

## الترخيص

MIT. حقوق النشر (c) 2026 Mohamed Salahy.

</div>
