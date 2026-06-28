# गीता सेतु

*भण्डार:* https://github.com/prannerta100/gita-setu

भगवद्गीता पर आधारित प्रश्नोत्तर प्रणाली। आप हिन्दी या अंग्रेज़ी में प्रश्न पूछें, यह प्रणाली गीता के सबसे उपयुक्त श्लोक ढूँढती है और 22 आचार्यों की टीकाओं से उत्तर संकलित करती है।

## कैसे काम करता है

1. **अर्थगत खोज (Semantic Retrieval)** — `text-embedding-3-large` मॉडल से 700 श्लोकों के सदिश (embeddings) बनाए जाते हैं। आपका प्रश्न encode होकर शीर्ष 5 श्लोक प्राप्त करता है (cosine similarity)।
2. **उत्तर संश्लेषण** — Gemini 2.5 Flash उन 5 श्लोकों की टीकाओं से अंग्रेज़ी एवं हिन्दी में उत्तर बनाता है, आचार्यों के उद्धरण सहित।

## आवश्यकताएँ

- Python 3.12
- Poetry
- OpenAI-संगत API प्रॉक्सी (embedding + chat दोनों)

## स्थापना

```bash
# भण्डार प्राप्त करें
git clone https://github.com/prannerta100/gita-setu.git
cd gita-setu

# निर्भरताएँ स्थापित करें
poetry install --no-root

# पर्यावरण चर सेट करें
export LLM_PROXY_URL="https://your-proxy/openai/v1"
export LLM_PROXY_TOKEN="your-token"

# सूचकांक बनाएँ (प्रथम बार, ~1 मिनट)
poetry run python index_builder.py

# सर्वर चलाएँ
poetry run python app.py
```

ब्राउज़र में `http://localhost:8080` खोलें।

## पर्यावरण चर

| चर | विवरण |
|---|---|
| `LLM_PROXY_URL` | OpenAI-संगत API का base URL |
| `LLM_PROXY_TOKEN` | API प्रमाणीकरण टोकन |

## परियोजना संरचना

```
gita-setu/
├── app.py              # Flask सर्वर (मुख्य प्रवेश बिन्दु)
├── index_builder.py    # डेटासेट से embedding सूचकांक निर्माण
├── templates/
│   └── index.html      # वेब अंतरपृष्ठ
├── static/
│   └── style.css       # शैली-पत्र
├── data/
│   ├── gita.jsonl      # मूल डेटासेट (HuggingFace से)
│   ├── verses.json     # प्रसंस्कृत श्लोक + टीकाएँ
│   └── embeddings.pkl  # सदिश सूचकांक
├── docs/               # विस्तृत विवरण (PDF + screenshots)
├── README.md           # संस्कृत में विवरण
└── README_hindi.md     # यह फ़ाइल (हिन्दी)
```

## प्रयुक्त प्रतिमान (Models)

| कार्य | प्रतिमान |
|---|---|
| Embedding | `openai/text-embedding-3-large` (3072-dim) |
| संश्लेषण | `google/gemini-2.5-flash` |

## डेटा स्रोत

श्लोक एवं टीकाएँ: [Voider22/bhagavad-gita-verses-sanskrit-translations](https://huggingface.co/datasets/Voider22/bhagavad-gita-verses-sanskrit-translations)

### उपलब्ध आचार्य (22)

शंकराचार्य, रामानुजाचार्य, मध्वाचार्य, वल्लभाचार्य, श्रीधर स्वामी, अभिनवगुप्त, जयतीर्थ, वेदान्तदेशिक, नीलकण्ठ, मधुसूदन सरस्वती, धनपति, पुरुषोत्तमजी, आनन्दगिरि, स्वामी शिवानन्द, स्वामी चिन्मयानन्द, स्वामी तेजोमयानन्द, स्वामी रामसुखदास, स्वामी गम्भीरानन्द, स्वामी आदिदेवानन्द, श्री पुरोहित स्वामी, डॉ. संकरनारायण, ए.सी. भक्तिवेदान्त स्वामी प्रभुपाद

## अनुज्ञपत्र

MIT
