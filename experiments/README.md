# experiments/ — именованные конфигурации запусков

Каждый эксперимент — JSON-файл `<name>.json`:

```json
{
  "note": "описание эксперимента",
  "overrides": { ...переопределения research_settings.json... }
}
```

Запуск: `python run_lab.py analyze --experiment <name>` (или `export-glm`).
Overrides накладываются поверх config/research_settings.json; эксперимент не
меняет исходные данные и не оптимизирует пороги по прибыли — это способ
зафиксировать конкретную конфигурацию исследования и её идентификатор.
