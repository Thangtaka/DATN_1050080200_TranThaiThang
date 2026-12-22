from django import template

from dashboard.permissions import mask_identifier

register = template.Library()


@register.filter
def mask_id(value, allowed):
    """{{ tx.customer.customer_id|mask_id:can.view_sensitive }} — che mã nếu không có quyền."""
    return value if allowed else mask_identifier(value)
