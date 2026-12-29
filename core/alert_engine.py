from core.database import Database


def get_alerts(db: Database, severity: str | None = None) -> list[dict]:
    alerts = db.list_rows("alerts")
    if severity:
        alerts = [alert for alert in alerts if alert["severity"] == severity]
    return alerts
