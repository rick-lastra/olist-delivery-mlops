SELECT
    order_id,
    order_purchase_timestamp,
    estimated_delivery_days,
    purchase_dow,
    purchase_month,
    purchase_hour,
    n_items,
    n_sellers,
    total_price,
    total_freight,
    total_weight_g,
    total_volume_cm3,
    same_state,
    haversine_km,
    seller_prev_orders,
    seller_prev_late_rate,
    is_late
FROM features.v_delivery_dataset
ORDER BY order_purchase_timestamp, order_id;