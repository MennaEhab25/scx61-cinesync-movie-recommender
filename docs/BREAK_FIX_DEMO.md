# CineSync — Break / Recover / Verify Demo

نفس فكرة سكشن Lab 5 (جزء **الكسر BREAK → DEBUG → FIX → VERIFY** وتحدي
**اقفل جهاز في نص الشغل**)، بس مطبقة على مشروع CineSync وSpark بدل Ray:

> هنكسر الـ Cluster بإيدينا في نص تدريب ALS، ونشوف Spark بيكتشف الـ Worker
> اللي وقع، يعيد تشغيل الـ Tasks بتاعته على الـ Workers اللي عايشين،
> ويكمل الشغل بنفس النتيجة.

ده بيثبت عمليًا أهم خاصية في الأنظمة الموزعة: **Fault Tolerance** عن طريق
إعادة حساب الـ Partitions الضائعة من الـ Lineage (RDD lineage)، بدل ما الـ Job
كله يقع زي ما كان بيحصل في MPI لو Rank واحد مات.

---

## الطريقة السريعة (سكريبت واحد)

من روت الريبو، والـ Cluster مبني قبل كده:

```bash
bash scripts/fault_injection_demo.sh
```

السكريبت بيعمل كل حاجة لوحده:

1. **SETUP** — بيكبّر الـ Cluster لـ 4 Spark Workers ويتأكد إنهم ALIVE
   من Spark Master REST API (`http://localhost:8080/json/`).
2. **RUN** — بيشغّل تدريب ALS على MovieLens 1M بنفس إعدادات الـ Benchmark
   (`rank=10, regParam=0.1, maxIter=5, seed=42, partitions=8`).
3. **BREAK** — بعد 15 ثانية من بدء التدريب، بيقتل Worker Container واحد
   (`docker kill`) في نص الشغل.
4. **OBSERVE** — بيطلع من لوج الـ Driver سطور الـ Recovery
   (`Lost executor` / `Task failed` / إعادة جدولة الـ Tasks).
5. **RECOVER** — بيرجع يشغّل الـ Worker اللي مات ويستنى لحد ما الـ 4
   يبقوا ALIVE تاني.
6. **VERIFY** — بيتأكد إن الـ Job خلص وإن الـ RMSE لسه **0.889161**
   زي الـ Benchmark المسجل، ويطبع `PASS`.

اختيارات:

```bash
BREAK_AFTER=20 bash scripts/fault_injection_demo.sh   # اقتل بعد 20 ثانية
BREAK_MODE=stop bash scripts/fault_injection_demo.sh  # إيقاف هادي بدل قتل مفاجئ
```

اللوج الكامل بيتحفظ في `docs/fault_injection_run.log` عشان يبقى دليل في العرض.

---

## الطريقة اليدوية (أقرب لشكل السكشن، Terminalين)

دي أحلى في العرض قدام البشمهندسة، لأنها بتشوف الكسر بيحصل لايف.

**Terminal 1 — شغّل التدريب على 4 Workers:**

```bash
docker compose up -d --scale spark-worker=4
docker exec cinesync-spark-master spark-submit \
  --master spark://spark-master:7077 \
  src/distributed/als_spark.py \
  --data data/ml-1m/ratings.dat \
  --rank 10 --reg 0.1 --max-iter 5 --seed 42 --partitions 8
```

**Terminal 2 — بسرعة، في نص التدريب، اقتل Worker:**

```bash
docker compose ps                      # شوف أسماء الـ Worker Containers
docker kill <spark-worker-container>   # الكسر
```

**لاحظ في Terminal 1 وفي Spark UI** (`http://localhost:8080`):

- رسالة فقدان Executor (`Lost executor ... worker lost`).
- الـ Tasks اللي كانت على الـ Worker الميت بتتعاد على الـ 3 اللي عايشين.
- الـ Job بيكمل وبيخلص، والـ RMSE بيطلع **0.889161** زي ما هو.

**الإصلاح / الاسترجاع — رجّع الـ Worker:**

```bash
docker start <spark-worker-container>
docker compose ps                      # اتأكد إنه رجع Up
```

أو من الـ Master REST API: عدد الـ Workers الـ ALIVE رجع 4.

---

## ليه نجح؟ (الإجابة لو اتسألت)

- كل Partition في Spark معروف مصدرها وطريقة حسابها (**Lineage**)، فلو
  Executor مات، Spark يعيد حساب الـ Partitions الضائعة على Executor تاني
  بدل ما يبدأ من الصفر أو يفشل الـ Job.
- تدريب ALS هنا مالوش Side Effects (مش بيكتب ملفات ولا بيزود Counters
  أثناء الـ Tasks)، فإعادة تشغيل الـ Task آمنة وبتدي نفس النتيجة.
- عشان كده الـ RMSE ما اتغيرش: نفس البيانات، نفس الـ Seed، نفس الحساب —
  اللي اتغير بس مكان التنفيذ ووقته.

## ملحوظات صدق في العرض

- ده **Fault Injection مقصود** للعرض، مش قياس أداء؛ الوقت هيبقى أطول من
  الـ Benchmark العادي عشان إعادة الحساب، وده متوقع ومش رقم يتقارن.
- ما تقتلش الـ Master ولا كل الـ Workers؛ الفكرة إن Worker واحد يقع
  والباقي يشيل الشغل. لو الـ Master وقع، الـ Job بيقع فعلًا.
- جرّب السكريبت مرة قبل العرض على نفس الجهاز، وخلي لوج
  `docs/fault_injection_run.log` جاهز لو الوقت ضاق.

---

## إضافة اختيارية لملف `run.sh`

عشان تبقى جزء رسمي من المشروع زي `up / run / test / bench`:

```bash
  fault)
    bash scripts/fault_injection_demo.sh
    ;;
```

وتتحدث سطر الـ Usage إلى:

```bash
    echo "Usage: $0 {up|down|run|test|bench|fault}"
```

وساعتها التشغيل يبقى:

```bash
bash run.sh fault
```
