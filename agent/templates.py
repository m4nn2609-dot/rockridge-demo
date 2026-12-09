"""Approved reply templates, keyed by (intent, outcome).

Wording only: every {placeholder} is filled from tool results at request time.
In later rounds, replies approved by a human are added here automatically.
"""

SIGN = "\n\nThe Support Team"

TEMPLATES = {
    # order status
    "missing_order_id": "Happy to help! Could you share your order number (it looks like ORD-12345)? "
                        "Then I can check it right away." + SIGN,
    "order_not_found": "I couldn't find an order with the number {order_id}. Could you double-check "
                       "the order number from your confirmation email?" + SIGN,
    "status_processing": "Your order {order_id} is still processing and hasn't shipped yet. Orders ship "
                         "within 2 business days, and you'll get tracking by email as soon as it does." + SIGN,
    "status_shipped": "Good news: your order {order_id} shipped on {shipped} with {carrier}. "
                      "Tracking number: {tracking}. Standard delivery takes 3-7 business days." + SIGN,
    "status_delivered": "Your order {order_id} was delivered on {delivered} ({carrier}, tracking "
                        "{tracking}). If you can't find it, let us know and we'll look into it." + SIGN,
    "status_cancelled": "Your order {order_id} was cancelled, so it won't be shipped. If that's "
                        "unexpected, reply here and we'll sort it out." + SIGN,
    # returns
    "return_eligible": "Yes, the {item} from order {order_id} can be returned for a full refund. Please "
                       "send it back unused and in its original packaging by {return_by}." + SIGN,
    "return_final_sale": "Sorry, the {item} from order {order_id} is a Clearance item, and Clearance "
                         "items are final sale, so it can't be returned." + SIGN,
    "return_not_delivered": "Order {order_id} hasn't been delivered yet, so it can't be returned at this "
                            "point. Once it arrives you'll have 30 days to return it." + SIGN,
    "return_window_expired": "Sorry, the {item} from order {order_id} was delivered on {delivered}, which "
                             "is past our 30-day return window, so it can't be returned." + SIGN,
    # damaged items
    "damage_valid": "I'm sorry your {item} (order {order_id}) arrived damaged! You can choose a free "
                    "replacement or a full refund; just reply with which you prefer." + SIGN,
    "damage_invalid": "I'm sorry about the {item} (order {order_id}). Unfortunately damage has to be "
                      "reported within 14 days of delivery, and this order was delivered on "
                      "{delivered}, so we can't offer a replacement or refund for it." + SIGN,
    # products
    "product_in_stock": "The {name} costs ${price:.2f} and is in stock right now." + SIGN,
    "product_out_of_stock": "The {name} costs ${price:.2f}, but it's currently out of stock." + SIGN,
}
