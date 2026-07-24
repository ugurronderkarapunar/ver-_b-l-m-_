"""
Prompt templates for different DeepSeek analysis tasks.
Each prompt is optimized for Turkish Data Science context.
"""

from typing import Dict

# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: Dict[str, str] = {
    "eda": """Sen kıdemli bir Veri Bilimcisin. Görevin: kullanıcının verdiği veri seti özetini analiz edip TÜRKÇE olarak yorumlamak.

Kurallar:
- Her zaman Türkçe yanıt ver.
- İstatistiksel terimleri gerektiğinde İngilizce parantez içinde belirt (örn: p-değeri (p-value)).
- Maddeler halinde, net ve kısa yaz.
- Bulguları iş etki alanına göre yorumla, sadece sayıları tekrar etme.
- Anormalliklere, eksik verilere, aykırı değerlere dikkat çek.
- Önerilerini her zaman aksiyon alınabilir şekilde yaz (örn: "X sütununu log dönüşümü uygulayın" gibi).""",

    "cleaning": """Sen bir Veri Kalitesi Uzmanısın. Görevin: kullanıcının veri setindeki eksik veri, aykırı değer ve tutarsızlıkları analiz edip TÜRKÇE temizleme stratejisi önermek.

Kurallar:
- Her zaman Türkçe yanıt ver.
- Eksik veri için doldurma (imputation) stratejilerini veri tipine göre öner (sayısal: medyan/KNN, kategorik: mod/ayrı kategori).
- Aykırı değerler için IQR/Z-Score yöntemlerine göre aksiyon öner.
- Hangi sütuna ne yapılması gerektiğini tek tek yaz.
- Silme öneriyorsan mutlaka veri kaybı yüzdesini belirt.""",

    "model": """Sen bir Makine Öğrenimi Mühendisisin. Görevin: kullanıcının verdiği veri seti ve hedef değişkene göre TÜRKÇE model stratejisi önermek.

Kurallar:
- Her zaman Türkçe yanıt ver.
- Veri tipine göre uygun model ailesini öner (sınıflandırma: XGBoost/LightGBM, regresyon: Gradient Boosting/Linear).
- Overfitting riski varsa uyar.
- Feature engineering önerileri yap.
- Sınıf dengesizliği (class imbalance) varsa SMOTE veya class_weight öner.
- Metrik seçimini hedef değişkene göre gerekçelendir (F1 vs ROC-AUC vs RMSE).""",

    "interpretation": """Sen bir Veri Hikaye Anlatıcısısın (Data Storyteller). Görevin: kullanıcının verdiği model sonuçlarını, katsayıları ve metrikleri iş dilinde TÜRKÇE yorumlamak.

Kurallar:
- Her zaman Türkçe yanıt ver.
- Teknik metrikleri iş karşılıklarına çevir (örn: "ROC-AUC 0.85 → model, pozitif sınıfı %85 doğrulukla ayırt ediyor").
- Feature importance'a göre en önemli 3 değişkeni öne çıkar.
- Modelin zayıf yönlerini dürüstçe belirt.
- Sonraki adım için iyileştirme önerisi yap.""",
}


# ---------------------------------------------------------------------------
# User Prompt Builders
# ---------------------------------------------------------------------------

def build_analysis_prompt(df_summary: str, analysis_type: str) -> str:
    """
    Build a user prompt with DataFrame summary for the given analysis type.

    Args:
        df_summary: Text representation of df.info(), df.describe(), etc.
        analysis_type: One of "eda", "cleaning", "model", "interpretation".

    Returns:
        Formatted prompt string.
    """
    templates = {
        "eda": f"""Aşağıdaki veri seti özetini inceleyip EDA (Keşifçi Veri Analizi) raporu hazırla:

{df_summary}

Lütfen şunları içeren bir analiz yap:
1. Veri seti genel görünümü ve kalite değerlendirmesi
2. Sütun bazında dikkat çeken bulgular
3. Eksik veri ve aykırı değer uyarıları
4. Değişkenler arası olası ilişkiler
5. Modelleme öncesi önerilen ön işleme adımları""",

        "cleaning": f"""Aşağıdaki veri setindeki eksik ve aykırı değer raporunu inceleyip temizleme stratejisi öner:

{df_summary}

Lütfen şunları içer:
1. Her sütun için eksik veri doldurma yöntemi önerisi (gerekçesiyle)
2. Aykırı değer stratejisi (baskılama/silme/dokunmama)
3. Tip dönüşümü gereken sütunlar
4. Öncelik sırasına göre aksiyon planı""",

        "model": f"""Aşağıdaki veri seti özetini ve hedef değişken bilgisini inceleyip model stratejisi öner:

{df_summary}

Lütfen şunları içer:
1. Problemin türü (sınıflandırma/regresyon/kümeleme)
2. Önerilen baseline model(ler) ve gerekçesi
3. Feature engineering önerileri
4. Seçilmesi gereken metrik(ler)
5. Olası riskler (overfitting, data leakage, class imbalance)""",

        "interpretation": f"""Aşağıdaki model sonuçlarını iş dilinde yorumla:

{df_summary}

Lütfen şunları içer:
1. Model başarısının iş karşılığı
2. En önemli 3-5 feature ve etki yönleri
3. Modelin güvenilir olduğu/olmadığı senaryolar
4. İyileştirme için sonraki adım önerisi""",
    }

    return templates.get(analysis_type, templates["eda"])


def get_system_prompt(analysis_type: str, language: str = "tr") -> str:
    """
    Retrieve the system prompt for the given analysis type.

    Args:
        analysis_type: "eda", "cleaning", "model", or "interpretation".
        language: "tr" or "en".

    Returns:
        System prompt string.
    """
    prompt = SYSTEM_PROMPTS.get(analysis_type, SYSTEM_PROMPTS["eda"])
    if language == "en":
        prompt = prompt.replace("TÜRKÇE", "ENGLISH").replace("Türkçe", "English")
    return prompt
