from app.controller.scheduler import (
    ScheduledForecast, ForecastExecution, ScheduleFrequency, ScheduleStatus,
    start_scheduler, stop_scheduler, get_scheduler_status
)

async def startup_event():
    start_scheduler()
    # logger.info("Forecast scheduler started")

async def shutdown_event():
    stop_scheduler()
    # logger.info("Forecast scheduler stopped")
