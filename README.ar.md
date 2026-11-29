<div dir="rtl" align="right">

# Darkmatter

نوى (kernels) تعلّم آلي واعية بالعتاد، مع أدلة صحيحة قابلة لإعادة الإنتاج وعابرة للأطر.

**Negative** · مشروع من محفظة Negative · <a href="README.md">English</a> · <strong>العربية</strong>

<p>
  <a href="README.md"><img alt="Negative" src="assets/negative-mark.svg" width="34" height="34"></a>
  <br>
  <sub><a href="README.md">English</a> · العربية</sub>
</p>

</div>

<p>
  <a href="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/PYTHON-3.12-3776ab?logo=python&logoColor=white">
  <img alt="PyTorch 2.15" src="https://img.shields.io/badge/PYTORCH-2.15-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="اختبارات: 54" src="https://img.shields.io/badge/TESTS-54-39c5cf">
  <img alt="الترخيص: MIT" src="https://img.shields.io/badge/LICENSE-MIT-2ea043">
</p>

اسم التوزيع واسم الاستيراد كلاهما `darkmatter`.

هذا المستند مكتوب من اليمين إلى اليسار؛ الأوامر والمسارات وأسماء المعرّفات تبقى
بالاتجاه اللاتيني داخل كتل الشيفرة، وهي المعتمدة عند النسخ والتنفيذ.

## ما هو Darkmatter

يدرس Darkmatter الحوسبة التي تقع تحت واجهة الأطر عالية المستوى وينفّذها: نوى GPU،
ونقل الذاكرة، والصحة العددية، والأداء المقيس. ويحتوي حاليًا على نواتين مدمجتين
مُختبَرتين مقابل مرجع — RMSNorm وattention على طراز FlashAttention-2 — تُقارنان
بـ PyTorch و`torch.compile` وJAX وSDPA. إنه مشروع نوى وأدلة، لا إطار تدريب.

## القدرات الحالية

- **مرجع RMSNorm مع اختبار مطابق للصيغة اليدوية** —
  `src/darkmatter/kernels/rmsnorm.py`، و`tests/test_rmsnorm.py` (5 اختبارات).
- **RMSNorm مدمج في Triton** (برنامج واحد لكل صف، وتمريرة واحدة) —
  `src/darkmatter/kernels/rmsnorm_triton.py`؛ وتكافؤ fp32/fp16/bf16 في
  `tests/test_rmsnorm_parity.py` (13 اختبارًا).
- **خطوط أساس `torch.compile` وJAX/XLA للدلالات نفسها** — `rmsnorm_torch.py`،
  و`rmsnorm_jax.py`؛ والتكافؤ جزء من المجموعة نفسها. وJAX مجموعة اعتماديات
  اختيارية تُتخطى بنظافة عند غيابها.
- **Attention أمامي مدمج بـ softmax متصل وتمويه سببي** —
  `src/darkmatter/kernels/attention_triton.py`؛ وتكافؤ Triton مقابل المرجع
  الساذج مقابل SDPA عبر أنواع البيانات والحالتين السببية وغير السببية والأشكال في
  `tests/test_attention_parity.py` (18 اختبارًا).
- **مسار صحة على CPU** — `tests/test_attention_cpu.py` (10 اختبارات) واختبارات
  المرجع غير المقيَّدة؛ ويشغّل `pytest -m "not gpu"` عدد 22 اختبارًا بلا CUDA.
- **أداة قياس بأحداث CUDA مع مخرجات JSON كاملة** — `bench/compare_rmsnorm.py`،
  و`bench/compare_attention.py`؛ تسجّل الإصدارات وبرنامج التشغيل وبيانات GPU،
  وكل عيّنة، والحد الأدنى والوسيط والمتوسط والحد الأقصى، وp05/p95، وذُرى المخصّص،
  وحدود الخطأ.
- **CI يفصل CPU عن GPU** — `.github/workflows/ci.yml`: مهمة CPU فقط على مستضيف
  GitHub، ومهمة RTX 4060 اختيارية على مشغّل مستضاف ذاتيًا، و
  `.github/scripts/check-cpu-coverage.py` التي تفشل إذا توقف عمل CPU عن تغطية
  أي وحدة نوى قابلة للتشغيل على CPU.
- **أدلة مسجّلة** — `EVIDENCE.md` مع JSON الخام وسجل إعادة الإنتاج في
  `evidence/2026-11-21-rtx4060/`.

## المتطلبات والتثبيت

- Python 3.12 (يُنصَح بإدارته عبر `uv`).
- `torch==2.15.0` و`numpy==2.5.5` (اعتماديات أساسية).
- `triton==3.9.0` عبر المجموعة الاختيارية `bench` لتشغيل نوى Triton والقياسات.
- `pytest>=9,<10` عبر مجموعة التطوير `dev`.
- `jax[cuda13]` عبر المجموعة الاختيارية `jax` — غير مثبّتة في البيئة الافتراضية،
  واختباراتها وقياسها تُتخطى عند غيابها.

## البدء السريع

```sh
uv python install 3.12
uv sync --python 3.12 --frozen --extra bench --group dev --no-group jax
.venv/bin/python -m pytest -q                 # CPU + GPU when CUDA is available
.venv/bin/python -m pytest -q -m "not gpu"    # CPU only
```

بيئة CPU صريحة (تُثبت أيضًا أن اختبارات CUDA لا تنجح بصمت على حزمة CUDA):

```sh
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python torch==2.15.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python -e . --group dev
.venv-cpu/bin/python -c 'import torch; assert not torch.cuda.is_available()'
.venv-cpu/bin/python -m pytest -q -m "not gpu"
```

## الاستخدام

الاستيراد من الحزمة `darkmatter`:

```python
import torch
from darkmatter import rmsnorm, rmsnorm_triton
from darkmatter import attention_reference, attention_sdpa, attention_triton

x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
w = torch.ones(4096, device="cuda", dtype=torch.float16)

ref = rmsnorm(x, w)
fused = rmsnorm_triton(x, w)

q = torch.randn(4, 16, 1024, 64, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)

naive = attention_reference(q, k, v, causal=True)
sdpa = attention_sdpa(q, k, v, causal=True)
tri = attention_triton(q, k, v, causal=True)
```

`rmsnorm` هو المرجع الدلالي غير المدمج، و`rmsnorm_triton` نواة Triton مدمجة تعمل
على CUDA فقط.

### مرجع واجهة البرمجة (API)

| الدالة / الصنف | التوقيع | ملاحظات |
|---|---|---|
| `rmsnorm` | `rmsnorm(x, weight, eps=1e-6)` | المرجع الدلالي؛ يُسطّح الأبعاد البادئة على المحور الأخير؛ يرفع `ValueError` إذا لم يطابق طول `weight` المحور الأخير |
| `RMSNorm` | `RMSNorm(hidden_size, eps=1e-6)` | وحدة `nn.Module` بمعامل `weight` مُهيّأ إلى الآحاد |
| `rmsnorm_triton` | `rmsnorm_triton(x, weight, eps=1e-6)` | برنامج واحد لكل صف وتمريرة واحدة؛ يتطلب CUDA وTriton، ويرفع `RuntimeError` بدونهما |
| `rmsnorm_compiled` | `rmsnorm_compiled(x, weight, eps=1e-6)` | خط أساس `torch.compile` |
| `rmsnorm_jax` / `rmsnorm_jax_jit` | `rmsnorm_jax(x, weight, eps=1e-6)` | مرجع JAX ونسخته بـ `jit`؛ JAX اختياري |
| `attention_reference` | `attention_reference(q, k, v, causal=False)` | softmax ساذج بدقة fp32؛ الأشكال `(batch, heads, seq, head_dim)` |
| `attention_sdpa` | `attention_sdpa(q, k, v, causal=False)` | غلاف حول `scaled_dot_product_attention` |
| `attention_triton` | `attention_triton(q, k, v, causal=False)` | softmax متصل مدمج؛ `head_dim` يجب أن يكون 16/32/64/128؛ يتطلب CUDA |
| `triton_available` / `triton_attention_available` / `jax_available` | `() -> bool` | لفحص توفّر الاعتمادية الاختيارية |

### أدوات القياس

```sh
# RMSNorm: reference | triton | torch.compile | jax | all
.venv/bin/python -m bench.compare_rmsnorm --rows 4096 --cols 4096 \
  --dtype float16 --backend all --output evidence/run/rmsnorm.json

# Attention: batch | heads | seq | head-dim | dtype | causal
.venv/bin/python -m bench.compare_attention --batch 4 --heads 16 --seq 1024 \
  --head-dim 64 --dtype float16 --causal --output evidence/run/attention.json
```

| الخيار | `compare_rmsnorm` | `compare_attention` |
|---|---|---|
| الأبعاد | `--rows` (4096)، `--cols` (4096) | `--batch` (4)، `--heads` (16)، `--seq` (1024)، `--head-dim` (64) |
| نوع البيانات | `--dtype float16\|bfloat16\|float32` | نفسه |
| الخيارات | `--backend reference\|triton\|torch.compile\|jax\|all` | `--causal` لتفعيل التمويه السببي |
| القياس | `--warmup` (10)، `--iterations` (100) | `--warmup` (10)، `--iterations` (50) |
| الجهاز والمخرجات | `--device cuda\|cpu`، `--output <path>` | نفسه |

مخرجات JSON تتضمن `schema_version` و`recorded_at_utc`، وبيانات بيئة التشغيل
(`environment_info`)، وكل عيّنة (`samples_ms`)، والملخص الإحصائي، وذُرى ذاكرة
CUDA عند القياس على GPU. تُكتب الأدوات عبر
`write_json`، وتُحسب فروق الخطأ عبر `error_metrics`، ويُقاس الزمن عبر `cuda_time`.

## التحقق والاختبار

شُغّل على هذا الجهاز (NVIDIA RTX 4060 Laptop، برنامج التشغيل 620.73.04،
Python 3.12.16، torch 2.15.0+cu132، Triton 3.9.0):

```sh
.venv/bin/python -m pytest -q
.venv-cpu/bin/python -m pytest -q -m "not gpu"
.venv-cpu/bin/python .github/scripts/check-cpu-coverage.py
```

النتيجة المرصودة: **54 ناجحًا، 0 فاشل** في بيئة CUDA (22 على CPU + 32 اختبار
تكافؤ على GPU)؛ و**22 ناجحًا، 32 مستبعدًا** في بيئة CPU فقط؛ ويفيد فحص التغطية
`22 CPU-selected tests cover 3 kernel modules` ويخرج 0. والاختبار المتخطّى على
GPU ليس دليلًا على صحة GPU.

في CI: مهمة `cpu-correctness` تُثبّت PyTorch بنسخة CPU صريحة، وتتحقق من تطابق
`uv.lock` مع `pyproject.toml`، وتؤكد غياب CUDA، وتشغّل `pytest -m "not gpu"`،
ثم تفرض فحص التغطية. ومهمة `gpu-correctness` اختيارية عبر `workflow_dispatch`
مع `run_gpu: true`، وتعمل على مشغّل مستضاف ذاتيًا من نوع `rtx4060`.

## المعمارية والتنفيذ

```text
src/darkmatter/kernels/rmsnorm.py               مرجع RMSNorm
src/darkmatter/kernels/rmsnorm_triton.py        نواة Triton مدمجة
src/darkmatter/kernels/rmsnorm_torch.py         خط أساس torch.compile
src/darkmatter/kernels/rmsnorm_jax.py           مرجع JAX / jit
src/darkmatter/kernels/attention.py             مرجع attention الساذج
src/darkmatter/kernels/attention_triton.py      attention مدمج بـ softmax متصل
src/darkmatter/bench.py                         مساعدات قياس الأداء
bench/                                          مقارنات CLI ومخرجات JSON
tests/                                          مجموعات CPU واختبارات التكافؤ المقيّدة بـ CUDA
evidence/                                       JSON خام للقياس والصحة
```

مبدأ التنفيذ: **المرجع هو مصدر الحقيقة الدلالي**، وكل نواة مُسرَّعة يجب أن
تطابقه ضمن حدود خطأ عددي مُعلنة. نواة RMSNorm في Triton تُنفّذ الرياضيات نفسها
ببرنامج واحد لكل صف وتمريرة واحدة مع مجموع مربعات جارٍ، فتكون حركة الذاكرة O(1)
لكل عنصر بدل التمريرتين في تركيب PyTorch غير المدمج. ونواة attention تستخدم
softmax متصلًا (online softmax) مع كتل `BLOCK_M`/`BLOCK_N` وتمويه سببي، وتُشتق
كتلتها من `head_dim`.

## القياسات

وسائط مقيسة على RTX 4060 Laptop (8.0 GiB، قدرة 8.9)، برنامج التشغيل 620.70.06،
torch 2.15.0+cu132، Triton 3.9.0، CUDA 13.2. تسخين 10 تكرارات، و100 تكرار موقوت
لـ RMSNorm، وأحداث CUDA، ووسيط كل عيّنة محفوظة. JSON الخام في
`evidence/2026-11-21-rtx4060/raw/`؛ والجداول السابقة وأوامر إعادة الإنتاج في
`EVIDENCE.md`.

RMSNorm، 4096×4096، float16:

| الواجهة الخلفية | الوسيط |
|---|---:|
| مرجع PyTorch (غير مدمج) | 3.706 ms |
| Triton مدمج | 0.330 ms |
| `torch.compile` | 0.337 ms |
| JAX/XLA (`jit`) | 0.534 ms |

Attention أمامي، حزمة 4 × 16 رأسًا × 1024 طولًا × 64 بُعد رأس، float16:

| التهيئة | المرجع | SDPA | Triton مدمج |
|---|---:|---:|---:|
| غير سببي | 9.25 ms | 0.614 ms | 0.617 ms |
| سببي | 12.92 ms | **0.372 ms** | 0.632 ms |

الحدود: GPU واحد، ومجموعة أشكال واحدة، وزمن على مستوى النواة من أحداث CUDA (لا
زمن خطوة تدريب كاملة)، وذُرى المخصّص نسبية للعملية. يطابق Triton قيمة SDPA ضمن
~1% في الحالة غير السببية fp16 لكنه يتأخر عنها في الحالة السببية وفي `head_dim`
128؛ النواة صحيحة، لا مُحسَّنة لمورّد بعينه. أرقام JAX تختلف بين التشغيلات
المسجّلة؛ ولا يُدّعى ترتيب عالمي للواجهات الخلفية.

## استكشاف الأخطاء

| العَرَض | السبب المرجّح | المعالجة |
|---|---|---|
| `RuntimeError: Triton is required…` | Triton غير مثبّت (المجموعة `bench`) | `uv sync --extra bench` أو تثبيت `triton==3.9.0` |
| `RuntimeError: … requires a CUDA tensor` | تمرير مصفوفة على CPU إلى نواة GPU | انقل المصفوفات إلى `cuda` أو استخدم مسار المرجع |
| اختبارات GPU تُتخطى | لا جهاز CUDA متاح | هذا سلوك صحيح؛ التخطي ليس دليلًا على الصحة |
| `ValueError: weight length … does not match` | طول `weight` لا يطابق المحور الأخير | صحّح `hidden_size` |
| `ValueError: head_dim must be one of 16/32/64/128` | بُعد رأس غير مدعوم | استخدم أحد هذه الأبعاد |
| اختلاف أرقام JAX بين تشغيلين | اختيارات تجميع XLA | لا تعمّم؛ أعد القياس بنفس الأمر |
| فشل `uv lock --check` في CI | `uv.lock` غير متزامن مع `pyproject.toml` | أعد توليد القفل وأودعه |
| `check-cpu-coverage.py` يفشل | وحدة نوى فقدت آخر اختبار غير مقيَّد | أضف اختبار CPU للوحدة |
| تحذير `TRITON_DEFAULT_FP_FUSION` | افتراضي Triton 3.9 | سلوك متوقع؛ الأرقام produced بالافتراضيات |

## القيود

- نواتان فقط؛ لا حلقة تدريب ولا محسّن ولا محمّل بيانات ولا وقت تشغيل نموذج.
- صحة GPU مُثبتة على جهاز من صنف RTX 4060 المختبَر فقط؛ والمعماريات الأخرى غير
  متحقَّقة.
- القياسات على مستوى النواة وخاصة بأشكال محددة؛ لا تُعمّم على إنتاجية محوّل كاملة.
- مهمة CUDA في CI تتطلب مشغّلًا مستضافًا ذاتيًا وهي اختيارية، وليست ادّعاء GPU
  مستضافًا.
- JAX اختياري وغائب من البيئة الافتراضية؛ واختباراته وقياسه يُتخطّيان عند غيابه.

## خارطة الطريق (غير مُنفّذ)

- مقارنة cuBLAS/`torch.compile` مع اختزالات Triton المكتوبة يدويًا على أشكال أكثر.
- سطح منهجي لدقة/إنتاجية BF16 مقابل FP32.
- نوى إضافية (أنواع layernorm، وsoftmax، وGEMM epilogues).
- تغطية متعددة الـ GPU ومعماريات غير NVIDIA.

## الأدلة

- [`EVIDENCE.md`](EVIDENCE.md) — سجل القياسات والمنهجية وأوامر إعادة الإنتاج.
- [`evidence/2026-11-21-rtx4060/`](evidence/2026-11-21-rtx4060/) — JSON الخام
  وسجل إعادة الإنتاج على GPU وسجلات CPU.

## التوثيق

- [`README.md`](README.md) — النسخة الإنجليزية من هذا الملف.
- لا يوجد مجلد `docs/` منفصل في هذا المستودع؛ التوثيق كله في README و`EVIDENCE.md`.

النسخة الإنجليزية هي المرجع عند أي اختلاف في الصياغة.

## الترخيص

MIT — انظر `LICENSE`.
