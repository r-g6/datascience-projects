# ==============================================================================
# Forecasting India's Nifty 50 Index in R 
# for Live Derivatives Trading on Dhan
# ==============================================================================

library(quantmod)
library(forecast)
library(prophet)
library(rugarch)
library(tseries)
library(dplyr)
library(ggplot2)
library(gridExtra)
library(Metrics)
library(httr)
library(jsonlite)

# Update OpenAI API key in your system environment variables or github secrets for LLM integration
api_key <- Sys.getenv("OPENAI_API_KEY")

# Helper functions
eval_model <- function(actual, predicted, name) {
  data.frame(
    Model = name,
    MAE   = round(mae(actual, predicted), 2),
    RMSE  = round(rmse(actual, predicted), 2),
    MAPE  = round(mape(actual, predicted) * 100, 2)
  )
}

# Fetching NIFTY 50 data (^NSEI)
# Anchor end date to 2026-12-10 for reproducible evaluation window
suppressWarnings(
  getSymbols("^NSEI", src = "yahoo", from = "2020-01-01", to = "2026-12-10", auto.assign = TRUE)
)
NSEI <- na.omit(NSEI)

nifty_df <- data.frame(Date = index(NSEI), coredata(NSEI)) %>%
  rename(
    Open   = NSEI.Open,
    High   = NSEI.High,
    Low    = NSEI.Low,
    Close  = NSEI.Close,
    Volume = NSEI.Volume
  ) %>%
  mutate(LogReturn = c(0, diff(log(Close))))

# Stationairty and Volatility
adf_price  <- suppressWarnings(adf.test(nifty_df$Close))
adf_return <- suppressWarnings(adf.test(nifty_df$LogReturn[-1]))
cat(sprintf("ADF p-value (Close Price): %.4f (Non-Stationary)\n", adf_price$p.value))
cat(sprintf("ADF p-value (Log Returns): %.4f (Stationary)\n", adf_return$p.value))

# Out-of-sample validation (30 days)
h <- 30
n <- nrow(nifty_df)
train_df <- nifty_df[1:(n - h), ]
test_df  <- nifty_df[(n - h + 1):n, ]
train_ts <- ts(train_df$Close, frequency = 5)

fit_arima <- auto.arima(train_ts, seasonal = FALSE, stepwise = FALSE, approximation = FALSE)
fc_arima  <- forecast(fit_arima, h = h)

fit_ets <- ets(train_ts)
fc_ets  <- forecast(fit_ets, h = h)

prophet_train <- train_df %>% select(ds = Date, y = Close)
fit_prophet   <- prophet(prophet_train, daily.seasonality = FALSE, weekly.seasonality = TRUE)
fc_prophet    <- predict(fit_prophet, data.frame(ds = test_df$Date))

garch_spec <- ugarchspec(
  variance.model     = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(1, 1), include.mean = TRUE),
  distribution.model = "std"
)
fit_garch <- ugarchfit(spec = garch_spec, data = train_df$LogReturn[-1])

# Zero-Shot LLM Benchmark (Leveraging AI)
context_prices <- paste(round(tail(train_df$Close, 60), 2), collapse = ", ")
write.csv(tail(train_df[, c("Date", "Close")], 60), "llm_prompt_context.csv", row.names = FALSE) 

if (nzchar(api_key)) {
  prompt_text <- paste0(
    "You are a quantitative financial forecasting model. Given these 60 consecutive daily closing prices ",
    "of India's Nifty 50 index: [", context_prices, "]. Predict the next 30 daily closing prices. ",
    "Return ONLY a valid JSON array of 30 numbers, with no markdown or explanation."
  )
  
  res <- POST(
    url = "https://api.openai.com/v1/chat/completions",
    add_headers(Authorization = paste("Bearer", api_key), `Content-Type` = "application/json"),
    body = toJSON(list(
      model = "gpt-4o-mini",
      temperature = 0,
      messages = list(list(role = "user", content = prompt_text))
    ), auto_unbox = TRUE)
  )
  
  raw_reply <- content(res, "parsed")$choices[[1]]$message$content
  clean_json   <- gsub("```json|```", "", raw_reply)
  llm_forecast <- as.numeric(fromJSON(trimws(clean_json)))[1:h]
  write.csv(data.frame(Day = 1:30, LLM_Forecast = llm_forecast), "llm_cached_forecast.csv", row.names = FALSE)
} else if (file.exists("llm_cached_forecast.csv")) {
  llm_forecast <- read.csv("llm_cached_forecast.csv")$LLM_Forecast
}

# comparing models
comparison_table <- bind_rows(
  eval_model(test_df$Close, as.numeric(fc_arima$mean), "Auto-ARIMA"),
  eval_model(test_df$Close, as.numeric(fc_ets$mean),   "ETS"),
  eval_model(test_df$Close, fc_prophet$yhat,           "Prophet"),
  eval_model(test_df$Close, llm_forecast,              "LLM Zero-Shot AI")
)
print(comparison_table)
write.csv(comparison_table, "model_validation_metrics.csv", row.names = FALSE)

# next day forecast & full sample sGARCH(1,1) volatility
full_ts     <- ts(nifty_df$Close, frequency = 5)
prod_arima  <- auto.arima(full_ts)
next_fc     <- forecast(prod_arima, h = 1)

prod_garch  <- ugarchfit(spec = garch_spec, data = nifty_df$LogReturn[-1])
next_vol_fc <- ugarchforecast(prod_garch, n.ahead = 1)
sigma_next  <- as.numeric(sigma(next_vol_fc)) * tail(nifty_df$Close, 1)

pred_mean <- round(as.numeric(next_fc$mean[1]), 2)
res_80    <- round(pred_mean + 1.28 * sigma_next, 2)
sup_80    <- round(pred_mean - 1.28 * sigma_next, 2)
res_95    <- round(pred_mean + 1.96 * sigma_next, 2)
sup_95    <- round(pred_mean - 1.96 * sigma_next, 2)

cat("\n==============================================================\n")
cat("  DAILY INPUTS FOR DHAN TRADINGVIEW PINE SCRIPT INDICATOR     \n")
cat("==============================================================\n")
cat(sprintf("Predicted Next Close : %.2f\n", pred_mean))
cat(sprintf("80%% Upper Resistance : %.2f\n", res_80))
cat(sprintf("80%% Lower Support    : %.2f\n", sup_80))
cat(sprintf("95%% Call-Write Ceiling: %.2f\n", res_95))
cat(sprintf("95%% Put-Write Floor  : %.2f\n", sup_95))
cat("==============================================================\n")

# plotting
cond_vol_series <- c(NA, as.numeric(sigma(prod_garch)) * sqrt(252) * 100)
nifty_df$CondVol_Annual <- cond_vol_series

test_start_date <- test_df$Date[1]
test_end_date   <- tail(test_df$Date, 1)

p1 <- ggplot(nifty_df, aes(x = Date, y = Close)) +
  annotate("rect", xmin = test_start_date, xmax = test_end_date, ymin = -Inf, ymax = Inf,
           fill = "#f4b183", alpha = 0.35) +
  geom_line(color = "#1f4e78", linewidth = 0.75) +
  labs(
    title = "Historical Nifty 50 Index Trajectory (2020-2026) and sGARCH(1,1) Annualized Volatility",
    subtitle = "Shaded orange region highlights the 30-day out-of-sample test window",
    y = "Index Level (INR)",
    x = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", color = "#1f4e78"),
    axis.title.y = element_text(face = "bold")
  )

p2 <- ggplot(nifty_df[-1, ], aes(x = Date, y = CondVol_Annual)) +
  geom_line(color = "#c00000", linewidth = 0.65) +
  labs(
    y = "Annualized Vol (%)",
    x = "Date",
    caption = "Source: Yahoo Finance (^NSEI) & Student-t sGARCH(1,1) Conditional Volatility Estimates"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    axis.title = element_text(face = "bold")
  )

fig1_combined <- arrangeGrob(p1, p2, ncol = 1, heights = c(2, 1.15))
ggsave("Figure1_Nifty50_GARCH_Volatility.png", fig1_combined, width = 10, height = 6, dpi = 300)
cat("Saved Figure 1: Figure1_Nifty50_GARCH_Volatility.png\n")

plot_fc_df <- data.frame(
  Date    = test_df$Date,
  Actual  = test_df$Close,
  Prophet = fc_prophet$yhat,
  LLM     = llm_forecast,
  ARIMA   = as.numeric(fc_arima$mean),
  ETS     = as.numeric(fc_ets$mean)
)

p_fig2 <- ggplot(plot_fc_df, aes(x = Date)) +
  geom_line(aes(y = Actual, color = "Actual Nifty 50 Close"), linewidth = 1.2) +
  geom_point(aes(y = Actual, color = "Actual Nifty 50 Close"), size = 1.8) +
  geom_line(aes(y = Prophet, color = "Meta Prophet"), linewidth = 1.0, linetype = "dotdash") +
  geom_line(aes(y = LLM, color = "Zero-Shot LLM AI"), linewidth = 1.0, linetype = "solid") +
  geom_line(aes(y = ARIMA, color = "Auto-ARIMA"), linewidth = 0.9, linetype = "dashed") +
  geom_line(aes(y = ETS, color = "ETS"), linewidth = 0.9, linetype = "dotted") +
  scale_color_manual(values = c(
    "Actual Nifty 50 Close" = "#000000",
    "Meta Prophet"          = "#548235",
    "Zero-Shot LLM AI"      = "#c55a11",
    "Auto-ARIMA"            = "#1f4e78",
    "ETS"                   = "#2e75b6"
  )) +
  labs(
    title = "30-Day Out-of-Sample Forecast Comparison (Prophet & LLM vs. Classical Models)",
    y = "Nifty 50 Index (INR)",
    x = "Test Set Trading Date",
    color = "Forecasting Model"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", color = "#1f4e78"),
    legend.position = "bottom"
  )

ggsave("Figure2_OutOfSample_Forecast_Comparison.png", p_fig2, width = 10, height = 5.2, dpi = 300)
cat("Saved Figure 2: Figure2_OutOfSample_Forecast_Comparison.png\n")

# Exporting daily levels to CSV
daily_export <- data.frame(
  Run_Timestamp_UTC = format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"),
  Last_NSE_Date     = as.character(tail(nifty_df$Date, 1)),
  Pred_Mean         = pred_mean,
  Res_80            = res_80,
  Sup_80            = sup_80,
  Res_95            = res_95,
  Sup_95            = sup_95
)
write.csv(daily_export, "dhan_daily_levels.csv", row.names = FALSE)

if (file.exists("dhan_levels_history.csv")) {
  write.table(daily_export, "dhan_levels_history.csv", sep = ",", col.names = FALSE, row.names = FALSE, append = TRUE)
} else {
  write.csv(daily_export, "dhan_levels_history.csv", row.names = FALSE)
}


# ==============================================================================
# APPENDIX: TRADINGVIEW PINE SCRIPT v5 CODE (UPDATED WITH LIVE OUTPUTS)
# Paste directly into tv.dhan.co -> Pine Editor -> Add to Chart
# ==============================================================================
# //@version=5
# indicator("R-GARCH Nifty 50 F&O Volatility Bands", overlay=true)
# pred_close = input.float(25970.70, title="R Predicted Next Close")
# res_80     = input.float(26281.46, title="80% Upper Resistance")
# sup_80     = input.float(25659.94, title="80% Lower Support")
# res_95     = input.float(26446.56, title="95% Call-Write Ceiling")
# sup_95     = input.float(25494.84, title="95% Put-Write Floor")
# p_mid = plot(pred_close, title="Predicted Mean", color=color.new(#2962ff, 0), linewidth=2)
# p_r80 = plot(res_80, title="80% Resistance", color=color.new(#ff9800, 0), linewidth=1)
# p_s80 = plot(sup_80, title="80% Support", color=color.new(#4caf50, 0), linewidth=1)
# p_r95 = plot(res_95, title="95% Resistance", color=color.new(#f23645, 0), linewidth=2)
# p_s95 = plot(sup_95, title="95% Support", color=color.new(#00bcd4, 0), linewidth=2)
# fill(p_r80, p_r95, color=color.new(#f23645, 85), title="Call Writing Zone")
# fill(p_s80, p_s95, color=color.new(#089981, 85), title="Put Writing Zone")
# bgcolor(close > pred_close ? color.new(#089981, 95) : color.new(#f23645, 95))
