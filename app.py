import os
import pickle
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load our dual engines safely at runtime initiation
with open('models/sales_xgb.pkl', 'rb') as f:
    sales_model = pickle.load(f)
with open('models/orders_xgb.pkl', 'rb') as f:
    orders_model = pickle.load(f)


@app.route('/', methods=['GET', 'POST'])
def index():
    insights = None
    form_data = {
        'Store_Type': '1', 'Location_Type': '1', 'Region_Code': '1',
        'Holiday': '0', 'Discount': '0', 'Month': '1', 'DayOfWeek': '1'
    }

    if request.method == 'POST':
        form_data = {k: request.form.get(k, '1') for k in form_data}

        # Build precise numerical feature vector for the model
        input_vector = pd.DataFrame([{
            'Store_Type': int(form_data['Store_Type']),
            'Location_Type': int(form_data['Location_Type']),
            'Region_Code': int(form_data['Region_Code']),
            'Holiday': int(form_data['Holiday']),
            'Discount': int(form_data['Discount']),
            'Month': int(form_data['Month']),
            'DayOfWeek': int(form_data['DayOfWeek']),
            'IsWeekend': 1 if int(form_data['DayOfWeek']) in [6, 7] else 0
        }])

        # Generate Dual Model Predictions
        pred_sales = max(0.0, float(sales_model.predict(input_vector)[0]))
        pred_orders = max(1.0, float(orders_model.predict(input_vector)[0]))
        avg_order_value = pred_sales / pred_orders

        # Strict 3-Pillar Operational Mapping Logic
        insights = {
            'sales': round(pred_sales, 2),
            'orders': round(pred_orders),
            'aov': round(avg_order_value, 2),

            # Pillar 1: Inventory Management
            'inventory_depth': "High Volume Stocking Required" if pred_orders > 800 else "Standard Lean Stocking",
            'safety_stock': round(pred_orders * 1.15),

            # Pillar 2: Financial Planning
            'projected_revenue': round(pred_sales * 0.90, 2),
            'capital_allocation': "Expand Variable Staff Budget" if pred_sales > 15000 else "Optimize Core Operations",

            # Pillar 3: Marketing and Promotions
            'promo_efficiency': "High Revenue Yield/Order" if avg_order_value > 25 else "Volume Driven / Low Ticket Margin",
            'traffic_flow': "Peak Traffic Spike (Manage Queues)" if pred_orders > 750 else "Stable Baseline Foot-Traffic"
        }

    return render_template('index.html', insights=insights, form=form_data)


if __name__ == '__main__':
    app.run(debug=True)