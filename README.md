# FiberSentinel

توأم رقمي لجهاز OTDR وتشخيص آلي لأعطال الألياف الضوئية.

## التشغيل
```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
fibersentinel serve                               # http://127.0.0.1:8000
```

## الأوامر
```bash
fibersentinel simulate examples/routes/metro.toml -o base.sor
fibersentinel simulate examples/scenarios/macrobend.toml -o bent.sor --seed 1
fibersentinel simulate examples/routes/metro.toml -o cut.sor --cut 7000
fibersentinel analyze base.sor [--json]
fibersentinel monitor base.sor cut.sor            # رمز الخروج: 0 سليم، 2 إنذار، 1 خطأ
fibersentinel bench --trials 100
```

## النشر
```bash
docker compose up -d --build
```
المنفذ مربوط بالجهاز المحلي فقط. **الخدمة بلا مصادقة ولا TLS**، فضعها خلف وكيل عكسي
(Caddy أو Nginx) يوفرهما قبل إتاحتها للشبكة. في منصات الحاويات يُقرأ المنفذ من `PORT`.

واجهة البرمجة: `POST /api/analyze` (جسم الطلب هو ملف SOR، بحد أقصى 2 ميجابايت)، و`GET /health`.

## البنية
| المجلد | الوظيفة |
|---|---|
| `twin/` | النموذج الفيزيائي الأمامي |
| `sor/` | قراءة وكتابة Telcordia SR-4731 |
| `analysis/` | كشف الأحداث وقياسها |
| `monitor/` | مقارنة القياس بخط الأساس |
| `validate/` | معيار Monte-Carlo |

## الحدود المعروفة
- الدقة مقيسة على بيانات من المحاكي نفسه فقط، ولم تُختبر على ملفات من أجهزة حقيقية.
- لا يوجد تحليل ثنائي الاتجاه أو مقارنة 1310/1550 لتمييز الانحناء من اللحام.
- انعكاسية القمة المقصوصة (المشبعة) أقل من الحقيقية، وتقدير ORL يتأثر بذلك.
- ثوابت عدم اليقين لم تُعاير، فاعتبر `*_sigma` تقريبية.
- فحص CRC الخاطئ يُتسامح معه عند التحليل (يظهر في `meta` للأثر).
